# Bag point-cloud renderer

Source: `/Users/ben/work/splatstudio-build/orin-drone/flight-ui-static/static/pc-renderer.js`

Source SHA-256: `c45a2e14afd5076bfa04211418271f6a8b98f6b9700bac55c18f859842a17969`.

Point rendering, framing, controls, and pose markers reused unchanged. Unused mesh loaders are disabled in this point-cloud-only adapter so no flight console or mesh-worker API is required. The separate Gaussian pane embeds the existing bundled SuperSplat viewer.
