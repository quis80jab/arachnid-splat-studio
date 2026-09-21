Ready for parent integration review; source delivery is frozen pending requested changes.

Portable patch: `patches/masked-cli.patch` (all new files, including binary fixtures).
Contract/integration/caveats: `HANDOFF.md`.
446 strict CPU checks + same 446 ASan/UBSan; 4 patch tests with 48 exact legacy
recipe serializations; patched trainer syntax passes. No GPU/native build/remote.
Masked continuation refuses before Session/output; capabilities remain unsupported.
