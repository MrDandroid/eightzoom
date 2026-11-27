"""Read-only verification of the recorded resource inventory and forecast arithmetic."""
import hashlib
import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GIB = 2**30


def read(name):
    return json.loads((ROOT / name).read_bytes())


def main():
    inventory = read('inventory.json')
    plan = read('resource-plan.json')
    assert hashlib.sha256((ROOT / 'inventory.json').read_bytes()).hexdigest() == plan['inventory_sha256']
    charged = sum(inventory['prior_roots_physical'].values()) + max(
        0, inventory['build_allocated_bytes'] - inventory['build_baseline_bytes'])
    assert charged == inventory['cumulative_charge_bytes'] == plan['measured']['cumulative_charge_bytes']
    assert 0 < 40 * GIB - charged < 3 * GIB
    for seed in ('11', '22', '33'):
        for stage in ('500000', '1000000'):
            item = inventory['checkpoints'][seed][stage]
            assert hashlib.sha256(Path(item['manifest_path']).read_bytes()).hexdigest() == item['manifest_sha256']
            for name, record in item['records'].items():
                p = Path(record['path'])
                assert p.stat().st_size == record['logical_bytes']
                if name in ('raw', 'average'):
                    with p.open('rb') as stream:
                        magic, infosets, slots = struct.unpack('<8sQQ', stream.read(24))
                    assert magic == b'PLBP4\0\0\0'
                    assert (infosets, slots) == (record['infosets'], record['used_slots'])
        rows = {r['boundary']: r for r in inventory['progress'][seed]}
        current = rows[1000000]
        crossings = []
        for start in (750000, 900000):
            rate = (current['used_slots'] - rows[start]['used_slots']) / (1000000 - start)
            crossings.append(1000000 + (current['capacity'] * 4 // 5 - current['used_slots']) / rate)
        expected = [math.floor(min(crossings)), math.ceil(max(crossings))]
        assert expected == plan['forecasts_by_seed'][seed]['predicted_current_arena_guard_iteration_range']
    for n in (1 << 29, 1 << 30):
        index = (n // 2) * 10 // 7
        row = plan['memory_geometry'][str(n)]
        assert row['store_reserved_bytes'] == 16 * index + 4 * n
        assert row['store_plus_post_reserved_bytes'] == 16 * index + 12 * n
        assert row['existing_preflight_required_available_bytes'] == 2 * (16 * index + 4 * n) + 4 * GIB
    large = plan['memory_geometry'][str(1 << 30)]
    assert large['existing_preflight_required_available_bytes'] > inventory['machine']['physical_ram']
    assert large['store_plus_post_reserved_bytes'] > 14 * GIB
    assert plan['proposal']['proposed_cumulative_artifact_limit_gib'] == 200
    assert plan['disk_plan_scenarios']['intermediate1p5m_and_final2m'][
        'cumulative_with20pct_new_output_margin_and_staging_if_uncompressed'] < 200 * GIB
    assert plan['actions'] == dict(files_deleted=0, models_modified=0, training_started=False,
                                   paid_services_started=False, resource_limits_changed=False)
    print(json.dumps(dict(passed=True,training_started=False,source_manifests_and_record_headers_match=True,
                          current_quota_gib=40,current_charge_gib=charged/GIB,
                          proposed_limits_are_not_authorizations=True)))


if __name__ == '__main__':
    main()
