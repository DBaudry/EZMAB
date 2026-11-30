# Source notices

This library consolidates and adapts algorithms from the historical research
repositories listed in `docs/policy_inventory.json`. The original snapshots are
local references; the runtime package never imports them.

The nonstationary and limited-memory implementations were informed by LB-SDA,
whose notice names **Copyright (c) 2021, YRussac**. Revenue allocation methods were
informed by Revenue_guaranteeing_bandits, whose notice reads **Copyright (c) 2022,
TBD**. Their original BSD 3-Clause notices are preserved verbatim in `LICENSES/`
and included in distribution metadata. The latter placeholder is retained as it
appears upstream; authorship metadata should be resolved before public release.

The independent BanditQ regression reference in `tests/test_revenue_papers.py`
adapts Abhishek Sinha's MATLAB equations from
`abhishek-sinha-tifr/BanditQ_UAI24`, commit
`54fc54f44782728663296940a4f748fc21aef695`. Its MIT notice is preserved in
`LICENSES/BanditQ-MIT.txt`. The reference uses its own Newton solver; the runtime
continues to use the maintained bracketed simplex solver.

Other inspected snapshots and the external SGB checkout are identified by source
path and function hash in the inventory. No blanket license is inferred from
those sources. A project-wide license and final attribution review remain release
work; these notices do not assign a license to all of EZ MAB.


Paper attribution is indexed separately in the [policy catalog](docs/policies/README.md),
with a [bibliography](docs/references.md) and [BibTeX](docs/references.bib).
Citing a paper credits the research contribution; it does not determine the
license of a source implementation or replace the preserved notices above.
