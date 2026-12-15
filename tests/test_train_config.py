from mcpvp.rl.train import apply_overrides


def test_apply_overrides_supports_nested_tables():
    cfg = {"ppo": {"lr": 2e-4}, "workers": 1}
    apply_overrides(cfg, ["ppo.lr=1.0e-4", "workers=4", "new.table=true"])
    assert cfg["ppo"]["lr"] == 1.0e-4
    assert cfg["workers"] == 4
    assert cfg["new"] == {"table": True}
