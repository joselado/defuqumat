"""The band offset of the eta_2 check under ``exclude_bands`` (the review, 2026-11-30).

``exchange_from_wannier`` aligns the direct bands (every solved band, from the lowest) with
the interpolated ones by

    offset = below + sum(1 for b in excluded_bands if b <= below + 1)

with ``below`` the number of kept bands under the model's lowest state and ``excluded_bands``
1-based among the solved bands, and then takes the contiguous slice
``direct[:, offset:offset + num_wann]``. The right columns are the kept bands themselves,
``kept[below:below + num_wann]``, which are contiguous only when no excluded band lies among
them. This script counts the cases where the columns differ, and among them those where
already the first column differs. No defuqumat import: it is the arithmetic of
``workflows/exchange.py`` lines 636 to 643 only.

    python3 notes/spin-orbital/stage5/review_checks/eta_offset.py
"""
import itertools

nsolve, num_wann = 10, 4
wrong, columns, total = [], 0, 0
for n_excl in range(0, 4):
    for excluded in itertools.combinations(range(1, nsolve + 1), n_excl):
        kept = [b for b in range(nsolve) if b + 1 not in excluded]       # _kept_bands
        for below in range(0, 3):
            total += 1
            code = below + sum(1 for b in excluded if b <= below + 1)
            right = kept[below]
            if list(range(code, code + num_wann)) != kept[below:below + num_wann]:
                columns += 1
            if code != right:
                wrong.append((excluded, below, code, right))
print(f"{total} cases (up to three excluded bands of {nsolve}, {num_wann} functions, 0 to 2 kept "
      f"bands under the window): the columns differ in {columns}, the first column in {len(wrong)}")
print("the first ones (excluded, below, the code's offset, the right one):")
for row in wrong[:12]:
    print("  ", row)
print("the usual semicore case, exclude_bands = (1, 2, 3, 4), no kept band under the window:",
      0 + sum(1 for b in (1, 2, 3, 4) if b <= 1), "against", 4)
