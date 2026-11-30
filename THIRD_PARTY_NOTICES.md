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

Other inspected snapshots and the external SGB checkout are identified by source
path and function hash in the inventory. No blanket license is inferred from
those sources. A project-wide license and final attribution review remain release
work; these notices do not assign a license to all of EZ MAB.
