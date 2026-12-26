"""Exercise the same HA action as the Incubator launcher."""

from dataclasses import replace
from unittest.mock import AsyncMock
from homeassistant.components import conversation
from homeassistant.components.intent import async_register_timer_handler
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from custom_components.local_openai.const import DOMAIN
from tests import test_benchmark as fixtures

config_entry = fixtures.config_entry
client_mock = fixtures.client_mock
socket_enabled = fixtures.socket_enabled


async def test_call_service(
    hass,
    config_entry,
    client_mock,
    hass_ws_client,
    hass_read_only_access_token,
):
    entity = conversation.async_get_agent(hass, "conversation.benchmark_agent")
    entity.subentry = replace(
        entity.subentry,
        data={
            **entity.options,
            "prompt_warmup": True,
            "prompt_warmup_device": "room_a",
        },
    )
    dev = dr.async_get(hass).async_get_or_create(
        config_entry_id=config_entry.entry_id, identifiers={(DOMAIN, "test_room_b")}
    )
    area = ar.async_get(hass).async_create("Room B")
    dr.async_get(hass).async_update_device(dev.id, area_id=area.id)
    create = AsyncMock()
    client_mock.with_options.return_value.chat.completions.create = create
    remove = async_register_timer_handler(hass, dev.id, lambda *a: None)
    try:
        ws = await hass_ws_client(hass)
        denied = await hass_ws_client(hass, access_token=hass_read_only_access_token)
        request = {
            "type": "call_service",
            "domain": DOMAIN,
            "service": "prepare_prompt",
            "service_data": {
                "agent_id": entity.entity_id,
                "source_device_id": dev.id,
                "language": "en",
            },
        }
        await denied.send_json_auto_id(dict(request))
        error = (await denied.receive_json())["error"]
        assert error["message"] == "Unauthorized"
        create.assert_not_awaited()
        await ws.send_json_auto_id(request)
        response = await ws.receive_json()
        assert response["success"], response
        create.assert_awaited_once()
        warm = create.await_args.kwargs
        assert warm["max_tokens"] == 1
        assert "You are in area Room B" in warm["messages"][0]["content"]
        assert any(
            t["function"]["name"].endswith("HassStartTimer") for t in warm["tools"]
        )
        request["service_data"]["source_device_id"] = "removed"
        await ws.send_json_auto_id(request)
        assert (await ws.receive_json())["success"]
        assert create.await_count == 2
        generic = create.await_args.kwargs
        assert "You are in area" not in generic["messages"][0]["content"]
        assert not any(
            t["function"]["name"].endswith("HassStartTimer") for t in generic["tools"]
        )
    finally:
        remove()
