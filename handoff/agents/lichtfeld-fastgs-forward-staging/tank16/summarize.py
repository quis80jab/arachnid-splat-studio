import json, pathlib, statistics
ST = pathlib.Path(__file__).parent
rows = []
for it in (200, 1000):
    for ras in ("vulkan-pinhole", "fastgs"):
        for opt in ("dense-fp32", "joint-quantized"):
            f = ST / f"run-{ras}-{opt}-{it}" / "report.json"
            if not f.exists(): rows.append((it, ras, opt, None)); continue
            r = json.load(open(f))
            b = [x["psnr_db"] for x in r["heldoutBefore"]]; a = [x["psnr_db"] for x in r["heldoutAfter"]]
            sb = [x["ssim"] for x in r["heldoutBefore"]]; sa = [x["ssim"] for x in r["heldoutAfter"]]
            rows.append((it, ras, opt, {"psnr_before": statistics.mean(b), "psnr_after": statistics.mean(a), "ssim_before": statistics.mean(sb), "ssim_after": statistics.mean(sa),
                                        "seconds": r["seconds"], "peak_mib": r["peakBufferBytes"] / 2**20, "per_frame_psnr": a, "per_frame_ssim": sa}))
out = {"rows": [{"iterations": it, "rasterizer": ras, "optimizer": opt, **(m or {"missing": True})} for it, ras, opt, m in rows]}
(ST / "summary.json").write_text(json.dumps(out, indent=2))
print("| iterations | rasterizer | optimizer | held-out PSNR dB before → after | SSIM before → after | wall s | s/it | peak buffer MiB |")
print("|---|---|---|---|---|---|---|---|")
for it, ras, opt, m in rows:
    if not m: print(f"| {it} | {ras} | {opt} | (missing) | | | | |"); continue
    print(f"| {it} | {ras} | {opt} | {m['psnr_before']:.4f} → {m['psnr_after']:.4f} | {m['ssim_before']:.4f} → {m['ssim_after']:.4f} | {m['seconds']:.1f} | {m['seconds']/it:.3f} | {m['peak_mib']:.1f} |")
