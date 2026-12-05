"""Forward chaining: ulangi rule sampai tidak ada fakta baru (data -> kesimpulan)."""
from .rules import RULES


def forward_chaining(frame):
    frame.reset_kesimpulan()
    ada_fakta_baru = True
    while ada_fakta_baru:
        ada_fakta_baru = False
        for r in RULES:
            if getattr(frame, r.slot) is None and r.kondisi(frame):
                setattr(frame, r.slot, r.nilai)
                frame.jejak.append(r.id)
                ada_fakta_baru = True
    return frame
