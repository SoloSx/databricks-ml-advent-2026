"""FeatureEngineeringClientを呼ぶ関数のテスト。手元ではモックで確かめる(22日目)。"""
from unittest.mock import MagicMock

from taxi_demand.features import CATALOG, SCHEMA, register_features


def fake_feature(name):
    feature = MagicMock()
    feature.name = name
    return feature


def test_register_only_missing_features():
    def get_feature(full_name):
        if full_name.endswith(".pickups_1h"):
            return fake_feature("pickups_1h")
        raise ValueError("not found")  # 未登録の名前に見立てる

    fe = MagicMock()
    fe.get_feature.side_effect = get_feature
    fe.register_feature.return_value = fake_feature("pickups_avg_24h")

    result = register_features(fe, [fake_feature("pickups_1h"), fake_feature("pickups_avg_24h")])

    fe.register_feature.assert_called_once()
    kwargs = fe.register_feature.call_args.kwargs
    assert (kwargs["catalog_name"], kwargs["schema_name"]) == (CATALOG, SCHEMA)
    assert kwargs["feature"].name == "pickups_avg_24h"
    assert [f.name for f in result] == ["pickups_1h", "pickups_avg_24h"]
