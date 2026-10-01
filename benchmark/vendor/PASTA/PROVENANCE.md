# PASTA source snapshot

- Upstream repository: https://github.com/rx-li/PASTA
- Base checkout commit: `a21907241630a1d4238d8e38bcb3247e22b134bb`
- The source files here were copied from the manuscript workspace checkout on 2026-09-29. Its working tree had local edits in `pasta/mapper.py` and `pasta/optimizer.py`, retained in this snapshot.

The local `mapper.py` edit assigns `lambda_4` to the correct mapping argument instead of repeating `lambda_3`, and omits a `learning_rate` constructor keyword unsupported by the local optimizer. The local `optimizer.py` edit skips empty neighborhood groups and uses zero-valued pathway terms when all groups are empty, avoiding an empty `torch.stack` failure.

No license file was present in the local checkout. Attribution and source comments are retained. Confirm the upstream licensing terms before public redistribution.
