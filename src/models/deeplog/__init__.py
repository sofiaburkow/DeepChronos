import json
import os
from pathlib import Path
import importlib
import torch.nn as nn

from deeplog import get_network_predicate, SymTensor, construct_transformation
from deeplog.formula.deeplogmodulefactory import DeepLogModuleFactory
from deeplog.systems.deepproblog import compile_to_module
from deeplog.systems.deepproblog.engine import SimpleEngine as Engine
from deeplog.systems.deepproblog.program import str_to_rules
from deeplog.module import Sequential


def load_logic_config():
    """Load the logic configuration from JSON file."""
    json_path = Path(__file__).parent / "logic.json"
    with open(json_path, "r") as f:
        return json.load(f)


def import_deeplog(dataset: str = "ait", scenario: str = "fox", logic: str = "temporal") -> nn.Module:
    config = load_logic_config()

    try:
        logic_config = config[dataset][scenario][logic]
    except KeyError:
        raise ValueError(f"Invalid combination of dataset, scenario, and logic: {dataset}, {scenario}, {logic}")
    
    print(f"Loading DeepLog model for dataset: {dataset}, scenario: {scenario}, logic: {logic}")

    file_name = logic_config["file_name"]
    file_path = os.path.join(os.path.dirname(__file__), "logics", dataset, scenario, logic, file_name)
    with open(file_path, 'r', encoding='utf-8') as file:
        code = file.read()

    print("=" * 80)
    print(f"Found DeepLog symbolic program")
    print("=" * 80)
    print(code.strip())
    print("=" * 80)

    program = tuple(str_to_rules(code))

    input_variables = logic_config.get("input_variables", None)
    assert isinstance(input_variables, list), "input_variables should be a list"
    assert all(isinstance(var, str) for var in input_variables), "All input variables should be strings"
    assert len(input_variables) > 0, "input_variables list should not be empty"
    data_shape = tuple(SymTensor((x,)) for x in input_variables)
    print(f"Loaded input variables: {input_variables} and obtained data shape: {data_shape}")

    output_predicate = logic_config.get("output_predicate", None)
    assert isinstance(output_predicate, str), "output_predicate should be a string"
    num_output_classes = logic_config.get("num_output_classes", 0)
    assert isinstance(num_output_classes, int) and num_output_classes > 0, "num_output_classes should be a positive integer"
    print(f"Loaded output predicate: {output_predicate}")
    print(f"Loaded number of output classes: {num_output_classes}")
    if num_output_classes <= 0:
        raise ValueError("Number of output classes must be positive")
    
    output_shape = SymTensor(["{}({},{})".format(output_predicate, ",".join(input_variables), i) for i in range(num_output_classes)])
    print(f"Loaded output shape: {output_shape}")


    atom_builders = {}
    custom_modules_module = importlib.import_module("src.deeplog.models.custom.modules")
    custom_predicates = logic_config.get("custom_predicates", {})
    assert isinstance(custom_predicates, dict), "custom_predicates should be a dictionary"
    if not custom_predicates:
        print("WARNING: No custom predicates found in the logic configuration.")
    else:
        print(f"Found {len(custom_predicates)} custom predicates: {custom_predicates}")
    for predicate_name, predicate_info in custom_predicates.items():
        if predicate_info['is_neural']:
            class_name = predicate_info.get("class_name", None)
            if class_name is None:
                raise ValueError(f"Custom predicate {predicate_name} is marked as neural but has no class_name specified.")
            model_class = getattr(custom_modules_module, class_name)
            print(f"Instantiating model class {model_class} for predicate {predicate_name}")
            custom_args = predicate_info.get("args", {})
            print(f"Custom arguments for {predicate_name}: {custom_args}")
            model_instance = model_class(**custom_args)
            print(f"model_instance for {predicate_name}: {model_instance}")
            predicate = get_network_predicate(
                functor=predicate_name,
                arity=predicate_info["arity"],
                structure=predicate_info["structure"],
                module=model_instance,
            )
            atom_builders.update({(predicate_name, 
                                   predicate_info["arity"], 
                                   predicate_info["structure"]): predicate})
        else:
            raise ValueError(f"Predicate {predicate_name} is not marked as neural. Only neural predicates are supported in this implementation.")

    print(f"Creating DeepLogModuleFactory with atom_builders: {atom_builders}...")
    factory = DeepLogModuleFactory(
        atom_builders=atom_builders,
    )
    print(f"Factory created: {factory}")

    result = Engine().get_query_result(
        program,
        factory,
    )
    print("result:", result)

    circuit_module = compile_to_module(
        result,
        factory,
    )

    print("circuit_module input shape:", circuit_module.get_input_shape())
    print("circuit_module output shape:", circuit_module.get_output_shape())

    build_transformations = False
    if build_transformations:
        data_module = construct_transformation(data_shape, circuit_module.get_input_shape())
        print("data_module input shape:", data_module.get_input_shape())
        print("data_module output shape:", data_module.get_output_shape())

        prediction_output_module = construct_transformation(circuit_module.get_output_shape(), output_shape)
        print("prediction_output_module input shape:", prediction_output_module.get_input_shape())
        print("prediction_output_module output shape:", prediction_output_module.get_output_shape())

        complete_module = Sequential(data_module, circuit_module, prediction_output_module)
    else:
        complete_module = Sequential(circuit_module)
    print(f"complete_module input shape: {complete_module.get_input_shape()}")
    print(f"length of complete_module input shape: {len(complete_module.get_input_shape())}")
    print(f"complete_module output shape: {complete_module.get_output_shape()}")
    print(f"length of complete_module output shape: {len(complete_module.get_output_shape())}")

    return complete_module


    

