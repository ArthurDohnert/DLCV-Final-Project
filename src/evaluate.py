"""Compara o Caminho A (1 imagem) e o Caminho B (2 imagens) de forma justa.

Os dois são avaliados nas MESMAS imagens inteiras e nos MESMOS pixels: onde há verdade
de altura e de disparidade (dentro do intervalo de disparidade do modelo B).

Conversão de B para metros: reta altura = a*disparidade + b ajustada em cada par na verdade
de solo (substitui a calibração das câmeras, que não vem nos arquivos da Track 2). Para não
favorecer B, A também é reportado com uma reta ajustada por par sobre a própria previsão
("A + ajuste"), um benefício maior do que o que B recebe.

Uso (notebook):
  .venv\\Scripts\\python -m src.evaluate --height runs\\unet_r34_local\\best.pt --stereo runs\\psmnet_local\\best.pt
  --stereo sgm usa o baseline clássico (Semi-Global Matching, CPU, sem rede neural).
  --solo acrescenta a análise post hoc "B relativo ao chão de A": a U-Net marca o chão (A < 1 m),
  uma superfície suave do terreno é ajustada à disparidade prevista nesses pixels e subtraída
  antes da conversão para metros (o estéreo mede terreno + objetos; o alvo é altura acima do solo).
Saídas em outputs/eval/: metrics.json, por_par.csv, figuras e previsões de alguns pares (.npz).
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD, Track2Stereo, load_split


def predict_disp(model, left, right, amp, strip=256, overlap=32):
    """PSMNet em faixas horizontais de largura total (as linhas epipolares são horizontais)."""
    h = left.shape[-2]
    out = torch.zeros(1, 1, h, left.shape[-1])
    y = 0
    while y < h:
        y0, y1 = max(0, y - overlap), min(h, y + strip + overlap)
        with torch.autocast(left.device.type, dtype=torch.float16, enabled=amp):
            d = model(left[..., y0:y1, :], right[..., y0:y1, :]).float().cpu()
        n = min(strip, h - y)
        out[..., y:y + n, :] = d[..., y - y0:y - y0 + n, :]
        y += strip
    return out[0, 0]


def fit_line(x, y):
    x, y = x.astype(np.float64), y.astype(np.float64)
    if x.size < 100 or x.std() < 1e-6:
        return None
    a = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    return a, y.mean() - a * x.mean()


def fit_auto(d, h, plane=False, max_n=200_000, iters=10, seed=0, a_max=None):
    """Ground-truth-free conversion of predicted disparity to height, anchored on Path A.

    Robust (Huber IRLS) inverse fit d ~ alpha*h_A + beta (+ terrain plane in d, since stereo sees
    terrain + objects), inverted to h = (d - terrain) / alpha. Regressing d on h_A instead of h on d
    avoids the slope attenuation caused by disparity noise on the (majority) ground pixels.
    Returns (height map, slope 1/alpha in m/px) or None when A shows no relief to anchor on.
    """
    H, W = d.shape
    idx = np.flatnonzero(np.isfinite(d) & np.isfinite(h))
    if idx.size < 1000:
        return None
    if idx.size > max_n:
        idx = np.random.default_rng(seed).choice(idx, max_n, replace=False)
    dd = d.ravel()[idx].astype(np.float64); hh = h.ravel()[idx].astype(np.float64)
    if hh.std() < 0.5:
        return None
    cols = [hh, np.ones_like(hh)]
    if plane:
        yy, xx = np.divmod(idx, W); cols += [xx / W - 0.5, yy / H - 0.5]
    X = np.stack(cols, 1); w = np.ones_like(dd)
    for _ in range(iters):
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(X * sw[:, None], dd * sw, rcond=None)[0]
        r = dd - X @ beta
        s = 1.4826 * np.median(np.abs(r)) + 1e-3
        w = np.minimum(1.0, 1.345 * s / np.maximum(np.abs(r), 1e-9))
    if a_max is not None and abs(beta[0]) < 1.0 / a_max:      # implausibly large scale: saturate at a_max
        beta[0] = np.sign(beta[0] if beta[0] != 0 else 1.0) / a_max
    elif abs(beta[0]) < 1e-3:
        return None
    base = beta[1]
    if plane:
        yy, xx = np.mgrid[0:H, 0:W]; base = base + beta[2] * (xx / W - 0.5) + beta[3] * (yy / H - 0.5)
    return ((d - base) / beta[0]).astype(np.float32), float(1 / beta[0])


GEOMETRIAS = [(0, 1, "< 1 m/px (boa)"), (1, 2, "1-2 m/px"), (2, 1e9, "> 2 m/px (ruim)")]


def combine(h_a, h_b, m_por_px):
    """Combinações de A e B, com regras fixadas antes de ver os resultados.

    media:      (A + B) / 2
    relevo:     no chão usa A, no que é alto usa B. Peso de B = 0 quando max(A, B) < 1 m,
                1 quando > 3 m, e cresce linearmente entre 1 e 3 m.
    relevo_geo: como relevo, mas usa só A quando a geometria do par é ruim (>= 2 m por pixel
                de disparidade); na prática essa geometria vem dos ângulos nos metadados.
    """
    w = np.clip((np.maximum(h_a, h_b) - 1.0) / 2.0, 0.0, 1.0)
    relevo = (1 - w) * h_a + w * h_b
    return {"AB_media": 0.5 * (h_a + h_b), "AB_relevo": relevo,
            "AB_relevo_geo": h_a if m_por_px >= 2 else relevo}


class Acc:
    def __init__(self):
        self.abs = self.sq = self.ok1 = self.n = 0.0

    def add(self, err):
        self.abs += np.abs(err).sum(); self.sq += (err ** 2).sum()
        self.ok1 += (np.abs(err) < 1.0).sum(); self.n += err.size

    def result(self):
        n = max(self.n, 1)
        return {"mae_m": float(self.abs / n), "rmse_m": float(math.sqrt(self.sq / n)), "erro_menor_1m": float(self.ok1 / n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", nargs="+", required=True,
                    help="checkpoint(s) do Caminho A (best.pt); several = ensemble (mean of predictions)")
    ap.add_argument("--stereo", nargs="+", required=True,
                    help="Caminho B: best.pt da PSMNet ou da RAFT-Stereo, pesos .pth da RAFT-Stereo sem ajuste, "
                         "ou 'sgm' (baseline clássico, sem aprendizado)")
    ap.add_argument("--raft-dir", default=None, help="repositório oficial da RAFT-Stereo (padrão: third_party/RAFT-Stereo)")
    ap.add_argument("--data", default="data/dfc2019/track2")
    ap.add_argument("--splits", default="outputs/inspect/splits.json")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--solo", action="store_true",
                    help="análise post hoc: converte B relativo ao terreno estimado nos pixels de chão de A")
    ap.add_argument("--solo-cobertura", type=float, default=0.25,
                    help="fração mínima de blocos 32x32 com chão; abaixo disso B fica com a reta original")
    ap.add_argument("--save-preds", type=int, default=5, help="quantos pares salvar em .npz e nas figuras")
    args = ap.parse_args()

    import segmentation_models_pytorch as smp
    from src.models.psmnet import PSMNetBasic

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    out = Path(args.out); (out / "preds").mkdir(parents=True, exist_ok=True)

    models_a = []
    for path in args.height:
        ck_a = torch.load(path, map_location=device, weights_only=False)
        model_a = smp.Unet(ck_a["args"]["encoder"], encoder_weights=None, in_channels=3, classes=1).to(device)
        model_a.load_state_dict(ck_a["model"]); model_a.eval(); models_a.append(model_a)
    is_sgm = len(args.stereo) == 1 and args.stereo[0].lower() == "sgm"
    ck_bs = [] if is_sgm else [torch.load(p_, map_location=device, weights_only=False) for p_ in args.stereo]
    ck_b = {} if is_sgm else ck_bs[0]
    is_raft = not is_sgm and ("model" not in ck_b or ck_b.get("args", {}).get("model") == "raft")
    if is_sgm:
        from src.models.sgm import sgm_disparity
        model_b = None; models_b = []
        min_d, max_d = -64, 128                     # mesmos pixels avaliados nas redes
        b_name, epoca_b = "B: 2 imagens (SGM clássico)", "sem treino"
    elif is_raft:
        from src.models.raft import RaftDisparity
        iters = ck_b.get("args", {}).get("valid_iters", 32)   # mesmas iterações usadas na validação do treino
        models_b = []
        for p_, ck_ in zip(args.stereo, ck_bs):
            model_b = RaftDisparity(args.raft_dir, mixed_precision=amp, valid_iters=iters).to(device)
            if "model" in ck_:
                model_b.load_state_dict(ck_["model"])
            else:
                model_b.load_pretrained(p_)   # pesos oficiais, sem ajuste ao US3D
            models_b.append(model_b)
        min_d, max_d = -64, 128                     # mesmos pixels avaliados na PSMNet
        b_name, epoca_b = "B: 2 imagens (RAFT-Stereo)", ck_b.get("epoch", "sem ajuste")
    else:
        min_d, max_d = ck_b["args"]["min_disp"], ck_b["args"]["max_disp"]
        models_b = []
        for ck_ in ck_bs:
            model_b = PSMNetBasic(max_d, min_d).to(device)
            model_b.load_state_dict(ck_["model"]); models_b.append(model_b)
        b_name, epoca_b = "B: 2 imagens (PSMNet)", ck_b["epoch"]
    for mb_ in models_b:
        mb_.eval()
    print(f"A: {args.height} (época {ck_a['epoch']}) | B: {args.stereo} (época {epoca_b})")
    mean_t = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    pairs = load_split(args.splits, args.split)
    ds = Track2Stereo(args.data, pairs, crop=None, train=False, augment=False)
    # baseline: altura média do conjunto de TREINO (não do conjunto avaliado)
    tr_pairs = load_split(args.splits, "train")
    tr_pairs = tr_pairs[:: max(1, len(tr_pairs) // 60)][:60]     # spread over all training tiles
    tr = Track2Stereo(args.data, tr_pairs, crop=None, train=False, augment=False)
    tot = cnt = 0.0
    slopes_tr = []
    for j in range(len(tr)):
        _, _, d_, dm_, a_, m_ = tr[j]
        tot += a_[m_].sum().item(); cnt += m_.sum().item()
        mm_ = (dm_[0] & m_[0]).numpy()
        ft_ = fit_line(d_[0].numpy()[mm_], a_[0].numpy()[mm_])
        if ft_ is not None:
            slopes_tr.append(abs(ft_[0]))
    mean_agl = tot / max(cnt, 1)
    # plausible disparity-to-height scale, from TRAINING pairs only; larger no-GT estimates are rejected
    a_max = 1.25 * max(slopes_tr) if slopes_tr else 5.0
    print(f"no-GT calibration: |a| <= {a_max:.2f} m/px (from {len(slopes_tr)} training pairs)")
    metodos = ["media", "A", "A_ajuste", "B", "AB_media", "AB_relevo", "AB_relevo_geo",
               "B_auto", "AB_relevo_auto", "B_autop", "AB_relevo_autop"]
    auto_fallback = {"auto": 0, "autop": 0}
    if args.solo:
        from src.terrain import superficie_solo
        metodos += ["B_solo", "AB_relevo_solo", "AB_relevo_geo_solo"]
    solo_usado = solo_recuo = 0
    acc = {k: Acc() for k in metodos}
    acc_geo = {nome: {k: Acc() for k in metodos} for _, _, nome in GEOMETRIAS}
    epe = d1 = nd = 0.0
    cobertura = []   # SGM: fração de pixels com resposta antes do preenchimento
    rows = []
    with torch.no_grad():
        for i in range(len(ds)):
            left, right, disp, dmask, agl, amask = ds[i]
            disp, agl = disp[0].numpy(), agl[0].numpy()
            m = (dmask[0] & amask[0]).numpy() & (disp >= min_d) & (disp < min_d + max_d)
            if m.sum() < 100:
                continue
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                h_a = np.mean([ma_(left[None].to(device)).float()[0, 0].cpu().numpy() for ma_ in models_a], 0)
            if is_sgm:  # imagens de volta para uint8; roda na CPU
                to_u8 = lambda x: ((x[None] * std_t + mean_t)[0] * 255).clamp(0, 255).round().byte().permute(1, 2, 0).numpy()
                d_b, cov = sgm_disparity(to_u8(left), to_u8(right), min_d, max_d)
                cobertura.append(cov)
            elif is_raft:  # a RAFT-Stereo recebe as imagens em 0-255 e processa a imagem inteira de uma vez
                raw_l = ((left[None] * std_t + mean_t) * 255).to(device)
                raw_r = ((right[None] * std_t + mean_t) * 255).to(device)
                d_b = np.mean([mb_(raw_l, raw_r).float()[0, 0].cpu().numpy() for mb_ in models_b], 0)
            else:
                d_b = np.mean([predict_disp(mb_, left[None].to(device), right[None].to(device), amp).numpy()
                               for mb_ in models_b], 0)
            cal = fit_line(disp[m], agl[m])          # geometria do par (verdade disp -> altura)
            fa = fit_line(h_a[m], agl[m])            # benefício extra dado a A
            if cal is None or fa is None:
                continue
            h_b = cal[0] * d_b + cal[1]
            h_a2 = fa[0] * h_a + fa[1]
            gt = agl[m]
            m_px = float(abs(cal[0]))
            geo = next(nome for lo, hi, nome in GEOMETRIAS if lo <= m_px < hi)
            comb = combine(h_a, h_b, m_px)
            preds = {"media": np.full_like(gt, mean_agl), "A": h_a[m], "A_ajuste": h_a2[m], "B": h_b[m]}
            extra = {}
            preds.update({k: v[m] for k, v in comb.items()})
            # no ground truth: line / line + terrain plane anchored on Path A's heights
            for tag, plane in (("auto", False), ("autop", True)):
                fa_ = fit_auto(d_b.astype(np.float64), h_a.astype(np.float64), plane, a_max=a_max)
                h_bx, a_x = (h_a, float("nan")) if fa_ is None else fa_
                auto_fallback[tag] += fa_ is None
                comb_x = combine(h_a, h_bx, abs(a_x) if fa_ is not None else 0.0)
                preds[f"B_{tag}"] = h_bx[m]
                preds[f"AB_relevo_{tag}"] = comb_x["AB_relevo"][m]
                extra[f"a_{tag}"] = a_x
            if args.solo:
                # chão segundo A; superfície do terreno na disparidade PREVISTA (nenhuma verdade aqui)
                chao = h_a < 1.0
                sup_b = superficie_solo(d_b.astype(np.float64), chao, min_cobertura=args.solo_cobertura)
                # calibração por par, como na avaliação oficial: verdade de disparidade e de altura,
                # com o terreno da verdade estimado da mesma forma (mesma máscara de chão de A)
                sup_g = superficie_solo(np.where(m, disp, 0.0), chao & m, min_cobertura=args.solo_cobertura)
                cal_s = None if sup_b is None or sup_g is None else fit_line(disp[m] - sup_g[m], agl[m])
                if cal_s is None:
                    h_bs = h_b; solo_recuo += 1           # pouco chão visível: mantém a reta original
                else:
                    h_bs = cal_s[0] * (d_b - sup_b) + cal_s[1]; solo_usado += 1
                comb_s = combine(h_a, h_bs, m_px)
                preds.update({"B_solo": h_bs[m], "AB_relevo_solo": comb_s["AB_relevo"][m],
                              "AB_relevo_geo_solo": comb_s["AB_relevo_geo"][m]})
            row = {"par": pairs[i], "geometria": geo, "a_true": float(cal[0]), **extra}
            for k, pred in preds.items():
                err = pred - gt
                acc[k].add(err); acc_geo[geo][k].add(err)
                row[f"{k}_rmse"] = float(np.sqrt((err ** 2).mean()))
                row[f"{k}_sae"] = float(np.abs(err).sum()); row[f"{k}_sse"] = float((err ** 2).sum())
                row[f"{k}_lt1"] = int((np.abs(err) < 1.0).sum())
            e = np.abs(d_b[m] - disp[m]); epe += e.sum(); d1 += (e > 3).sum(); nd += e.size
            row["B_epe_px"] = float(e.mean()); row["m_por_px"] = m_px
            row["n"] = int(gt.size); row["B_dae"] = float(e.sum()); row["B_d1n"] = int((e > 3).sum())
            rows.append(row)
            if i < args.save_preds:
                np.savez_compressed(out / "preds" / f"{pairs[i]}.npz", gt=np.where(amask[0].numpy(), agl, np.nan).astype(np.float16),
                                    a=h_a.astype(np.float16), b=h_b.astype(np.float16),
                                    ab=comb["AB_relevo_geo"].astype(np.float16), mask=m)
            print(f"{i + 1}/{len(ds)} {pairs[i]} | RMSE A {row['A_rmse']:.2f} m, B {row['B_rmse']:.2f} m", flush=True)

    res = {k: v.result() for k, v in acc.items()}
    res["B_disparidade"] = {"epe_px": float(epe / max(nd, 1)), "d1_3px": float(d1 / max(nd, 1))}
    if cobertura:
        res["B_disparidade"]["cobertura_sgm"] = float(np.mean(cobertura))
    res["pares_avaliados"] = len(rows)
    if args.solo:
        res["solo"] = {"pares_corrigidos": solo_usado, "pares_com_reta_original": solo_recuo,
                       "cobertura_minima": args.solo_cobertura}
    res["pixels_avaliados"] = int(acc["A"].n)
    res["auto_fallback_pairs"] = auto_fallback
    res["auto_a_max"] = a_max
    res["eval_version"] = 3          # 3: no-GT scale saturated at a_max; ensembles allowed
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    with open(out / "por_par.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print("\nResultado no split", args.split, f"({len(rows)} pares, mesmos pixels para todos):")
    names = {"media": "Baseline (altura média)", "A": "A: 1 imagem (U-Net)", "A_ajuste": "A + ajuste por par",
             "B": b_name, "AB_media": "A+B: média",
             "AB_relevo": "A+B: por relevo", "AB_relevo_geo": "A+B: relevo + geometria",
             "B_auto": "B, no-GT line", "AB_relevo_auto": "A+B relief, no-GT line",
             "B_autop": "B, no-GT line+plane", "AB_relevo_autop": "A+B relief, no-GT l+p"}
    if args.solo:
        names.update({"B_solo": "B rel. ao chão de A*", "AB_relevo_solo": "A+B: relevo, chão de A*",
                      "AB_relevo_geo_solo": "A+B: rel.+geo, chão de A*"})
    print(f"{'método':28s} {'MAE (m)':>8s} {'RMSE (m)':>9s} {'erro<1m':>8s}")
    for k, name in names.items():
        r = res[k]; print(f"{name:28s} {r['mae_m']:8.2f} {r['rmse_m']:9.2f} {r['erro_menor_1m']:8.1%}")
    print(f"B em disparidade: EPE {res['B_disparidade']['epe_px']:.2f} px, D1 {res['B_disparidade']['d1_3px']:.1%}")
    if args.solo:
        print(f"* análise post hoc: {solo_usado} pares corrigidos pelo terreno, "
              f"{solo_recuo} com pouco chão visível (mantida a reta original)")
    if cobertura:
        print(f"SGM: {np.mean(cobertura):.1%} dos pixels com resposta antes do preenchimento")

    # Geometria do par: quantos metros de altura cada pixel de disparidade representa.
    # Par com ângulo pequeno entre as duas vistas = muitos metros por pixel = estéreo pouco preciso.
    print("\nPor geometria do par (por pixel; 'vence A' = pares em que o método erra menos que A):")
    res["por_geometria"] = {}
    for _, _, nome in GEOMETRIAS:
        sel = [r for r in rows if r["geometria"] == nome]
        if not sel:
            continue
        res["por_geometria"][nome] = {"pares": len(sel)}
        print(f"  {nome} ({len(sel)} pares)")
        for k in ["A", "B", "AB_media", "AB_relevo", "AB_relevo_geo"] + (
                ["B_solo", "AB_relevo_solo", "AB_relevo_geo_solo"] if args.solo else []):
            r = acc_geo[nome][k].result()
            vence = sum(x[f"{k}_rmse"] < x["A_rmse"] for x in sel)
            res["por_geometria"][nome][k] = dict(r, vence_A=vence)
            extra = "" if k == "A" else f" | vence A em {vence}"
            print(f"    {names[k]:26s} MAE {r['mae_m']:5.2f} | RMSE {r['rmse_m']:5.2f} | erro<1m {r['erro_menor_1m']:6.1%}{extra}")
    (out / "metrics.json").write_text(json.dumps(res, indent=1))

    save_figure(out, pairs[: args.save_preds], ds)


def save_figure(out, pairs, ds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD
    files = [out / "preds" / f"{p}.npz" for p in pairs if (out / "preds" / f"{p}.npz").exists()][:3]
    if not files:
        return
    fig, axes = plt.subplots(len(files), 4, figsize=(15, 3.6 * len(files)), squeeze=False)
    for row, f in zip(axes, files):
        z = np.load(f); i = ds.pairs.index(f.stem)
        rgb = np.clip(ds[i][0].numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN, 0, 1)
        gt = z["gt"].astype(np.float32)
        vmax = np.nanpercentile(gt, 99.5)
        for ax, im, t in zip(row, [rgb, gt, z["a"].astype(np.float32), z["b"].astype(np.float32)],
                             ["imagem esquerda", "altura real (LiDAR)", "A: 1 imagem", "B: 2 imagens"]):
            h = ax.imshow(im) if im.ndim == 3 else ax.imshow(im, cmap="viridis", vmin=0, vmax=vmax)
            if im.ndim == 2:
                plt.colorbar(h, ax=ax, fraction=0.046)
            ax.set_title(f"{t}", fontsize=9); ax.axis("off")
    fig.tight_layout(); fig.savefig(out / "comparacao_A_B.png", dpi=90); plt.close(fig)
    print(f"Figura: {out / 'comparacao_A_B.png'}")


if __name__ == "__main__":
    main()
