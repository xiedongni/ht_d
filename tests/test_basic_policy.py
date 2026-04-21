from __future__ import annotations


def test_basic_policy_supports_function_targets():
    from src.impl.basic_policy import BasicPolicy

    policy = BasicPolicy(
        agent_name="blue_0",
        policy_module="src.testing.dummy_policy",
        policy="constant_action_policy",
        parameters={"value": 2.5},
    )

    assert policy.predict([1.0, 2.0, 3.0]) == 2.5


def test_basic_policy_supports_class_targets():
    from src.impl.basic_policy import BasicPolicy

    policy = BasicPolicy(
        agent_name="blue_0",
        policy_module="src.testing.dummy_policy",
        policy_class="ScaleObservationPolicy",
        parameters={"scale": 3.0, "offset": 1.0},
    )

    assert policy.predict([1.0, 2.0]) == 10.0


def test_basic_policy_selects_agent_specific_observation():
    from src.impl.basic_policy import BasicPolicy

    policy = BasicPolicy(
        agent_name="blue_1",
        policy_module="src.testing.dummy_policy",
        policy_class="ScaleObservationPolicy",
        parameters={"scale": 2.0},
    )

    assert policy.predict({"blue_0": [1.0], "blue_1": [1.5, 0.5]}) == 4.0


def test_basic_policy_tolerates_runtime_only_objects_in_config():
    from src.impl.basic_policy import BasicPolicy

    class NonCopyableRuntimeObject:
        def __deepcopy__(self, memo):
            raise RuntimeError("runtime object must not be deep-copied")

    policy = BasicPolicy(
        agent_name="blue_0",
        policy_module="src.testing.dummy_policy",
        policy="constant_action_policy",
        env=NonCopyableRuntimeObject(),
        parameters={"value": 7.0},
    )

    assert policy.predict([0.0]) == 7.0
