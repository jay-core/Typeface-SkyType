"""Tiny connected-component helper (no scipy): number of enclosed background regions."""
import numpy as np


def count_holes(mask):
    bg = ~np.pad(mask, 1, constant_values=False)
    H, W = bg.shape
    lab = np.zeros(bg.shape, int); n = 0
    for y in range(H):
        for x in range(W):
            if bg[y, x] and not lab[y, x]:
                n += 1; stack = [(y, x)]; lab[y, x] = n
                while stack:
                    cy, cx = stack.pop()
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < H and 0 <= nx < W and bg[ny, nx] and not lab[ny, nx]:
                            lab[ny, nx] = n; stack.append((ny, nx))
    return max(n - 1, 0)          # minus the outer background
