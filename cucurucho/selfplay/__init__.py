"""Self-play learners for Cucurucho (DESIGN.md "Self-play"): models A1 (SD-CFR), A2 (MMD), A3 (fictitious
play) and B (A + equity features). Every algorithm trains on any `DealSource` with exact action values from
`cucurucho.profile.action_values` and exports one `Policy`.

Modules: nets (CardSetNet, augmentation), layout (decision slots, context tables, records), algos (the three
update rules), policy_net (NetPolicy), train (the loop and CLI)."""
