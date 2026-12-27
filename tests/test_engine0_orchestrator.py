from app.engine0_orchestrator import Orchestrator


def test_telegram_alert_candidates_match_the_visible_qualified_basket():
    ranked = [
        {"symbol": "PF_TOP", "eligible": True, "basket_member": True},
        {"symbol": "PF_OUTSIDE", "eligible": True, "basket_member": False},
        {"symbol": "PF_MONITOR", "eligible": False, "basket_member": True},
    ]
    assert [x["symbol"] for x in Orchestrator._alert_candidates(ranked)] == ["PF_TOP"]


def test_telegram_menu_is_sent_once_when_enabled():
    class Notifier:
        enabled = True

        def __init__(self):
            self.calls = 0

        def send_menu(self):
            self.calls += 1
            return True

    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.notifier = Notifier()
    orchestrator._telegram_menu_sent = False
    orchestrator._ensure_telegram_menu()
    orchestrator._ensure_telegram_menu()
    assert orchestrator.notifier.calls == 1
    assert orchestrator._telegram_menu_sent is True



def test_btc_context_prefers_pf_linear_contract_over_higher_ranked_pi():
    from types import SimpleNamespace

    snapshots = [
        SimpleNamespace(symbol="PI_XBTUSD", quote_volume=1_000_000),
        SimpleNamespace(symbol="PF_XBTUSD", quote_volume=500_000),
    ]
    selected = Orchestrator._select_btc_snapshot(snapshots)
    assert selected.symbol == "PF_XBTUSD"
