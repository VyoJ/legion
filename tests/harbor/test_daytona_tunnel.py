"""backend daytona with message_board.transport tunnel: the board and model stay on this machine,
the sandbox gets no network."""

from types import SimpleNamespace

import pytest
from harbor.environments.daytona import DaytonaEnvironment
from harbor.models.task.config import NetworkMode, NetworkPolicy

from legion.harbor.envs import ENVIRONMENTS, Daytona
from legion.harbor.launch import environment_config
from legion.harbor.resources import for_backend
from legion.harbor.spec import Spec


def spec(backend="daytona", transport="tunnel"):
    return Spec.model_validate({
        "name": "t", "compute": "local", "model": "m", "naming": "consecutive-id",
        "inference": {"urls": ["http://127.0.0.1:8000/v1"], "api_key_env": "VLLM_KEY",
                      "api_format": "vllm_chat_completions"},
        "task": {"repo": "o/r", "revision": "0" * 40, "selector": "x"},
        "agents": {"count": 4}, "team_file": "team.md", "workers": {"agents_per_worker": 4},
        "environment": {"backend": backend}, "loop": {"prompt": "go", "every": "1h",
                                                          "while": {"until": "30m"}},
        "limits": {"run_timeout_seconds": 2400},
        "resources": {"message_board": {"channels": ["general"], "transport": transport}}})


def test_a_local_board_is_allowed_on_daytona_only_through_the_tunnel():
    assert spec().resources["message_board"]["transport"] == "tunnel"
    with pytest.raises(ValueError):
        spec(transport="http")
    with pytest.raises(ValueError, match="tunnel needs"):
        spec(backend="docker")


def test_the_backend_keeps_the_tunnel_transport():
    board = {"message_board": {"channels": ["general"], "transport": "tunnel"}}
    assert for_backend(board, "daytona")["message_board"]["transport"] == "tunnel"


def test_environment_config_names_the_daytona_class():
    config = environment_config(spec())
    assert config.import_path == ENVIRONMENTS["daytona"] and config.delete


@pytest.mark.parametrize("hosts", [["127.0.0.1"], ["localhost", "127.0.0.1"], []])
def test_loopback_hosts_leave_the_whole_network_blocked(hosts):
    env = object.__new__(Daytona)
    policy = NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=hosts)
    assert DaytonaEnvironment._network_kwargs(env, policy) == {"network_block_all": True}


def test_a_real_host_stays_in_the_allowlist():
    env = object.__new__(Daytona)
    policy = NetworkPolicy(network_mode=NetworkMode.ALLOWLIST,
                           allowed_hosts=["127.0.0.1", "example.com"])
    assert DaytonaEnvironment._network_kwargs(env, policy) == {
        "network_block_all": False, "domain_allow_list": "example.com"}


@pytest.mark.parametrize("blocked,hosts,calls", [
    (True, ["127.0.0.1"], 0), (False, ["127.0.0.1"], 1), (True, ["example.com"], 1)])
async def test_only_a_fully_blocked_sandbox_that_stays_so_skips_the_update(blocked, hosts, calls):
    sent = []

    async def update(**kwargs):
        sent.append(kwargs)

    env = object.__new__(Daytona)
    env._sandbox = SimpleNamespace(network_block_all=blocked, update_network_settings=update)
    await env._apply_network_policy(
        NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=hosts))
    assert len(sent) == calls
