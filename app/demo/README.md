# Synthetic demo outlets

**Everything in this folder is made up.** It contains no Kestrel claim, partner or ID.

- `demo_partners.csv`: 3 demo outlets used by the screen's examples, plus 200 background outlets (`DEMO-BG001` to `DEMO-BG200`).
  - **DEMO-01:** a new franchise that floods claims just under Rs 2,000 and has 8 confirmed frauds in Apr-Jun 2026.
  - **DEMO-02:** an established service centre with no fraud.
  - **DEMO-03:** a franchise with some near-limit claims and one old fraud.
- `demo_history.csv`: their claims, Apr 2025 - Aug 2026. `is_fraud` is filled only before 1 Jul 2026, the model's label cutoff, as in the real data.
- `make_demo_history.py`: the seeded script that makes both files. Run it with `python app/demo/make_demo_history.py`.

The background outlets exist only so that, without the real data pack, comparisons with "all outlets" look realistic: about 1.3% fraud and about 70% of claims under Rs 2,000. When the real pack is in `data/`, the API uses the real network instead. Real claims are always scored against real history only.
