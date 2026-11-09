# Download audit notes

- GitHub API HEAD lookup returned HTTP 403 rate limit; resolved with `git ls-remote` on the same author repositories. Fixed commits then fetched from GitHub codeload and hashed.
- Initial official HFL long transfer terminated at 88,807,618 bytes versus declared 411,578,458. It was never loaded or trained. Corrected downloader validates length and official LFS SHA-256. Full HFL file now verified against `1ded5a5a1c7841dee6e47942f7b5bf2bcf6f73ff19197580f852f7f638f86b35`.
- RoBERTa official long transfer hit `TimeoutError: The read operation timed out`; recovered by verified byte-range downloads. Complete 498,818,054-byte safetensors passed LFS SHA-256.
- Direct curl connection to huggingface.co timed out; Python honors existing Windows proxy 127.0.0.1:33210. Process-local proxy variables used for uv; no system proxy or driver changes.
- Emory M3FEND paper download through Python rejected its certificate chain; no TLS verification bypass was used. Web reader opened the paper once; subsequent requests timed out. Label evidence additionally follows the supplied v1.1 audited mapping and fixed author's loader with no reversal.
- CUDA wheel sourced from official PyTorch index and its `download-r2.pytorch.org` link; expected SHA-256 `138c66dcd0ed2f07aafba3ed8b7958e2bed893694990e0b4b55b6b2b4a336aa6`. Segments are resumable; completion requires whole-wheel hash, import and actual CUDA training probes, not just a successful HTTP response.
