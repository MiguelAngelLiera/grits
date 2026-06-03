import json
import re
from collections import defaultdict
from itertools import groupby
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

DATAPOINTS_KEY = "datapoints"
GROUP_KEY = "group"
DATAGROUP_KEY = "datagroup"
NAME_KEY = "name"
VALUE_KEY = "value"


def filter_datapoints_by_group(
    datapoints: List[Dict[str, Any]], group_value: str, group_key: str = GROUP_KEY
) -> List[Dict[str, Any]]:
    """
    Filter a list of datapoints by a specific group value.

    Args:
        datapoints (List[Dict[str, Any]]): A list of datapoints to be filtered.
        group_value (str): The value of the group to filter by.
        group_key (str): The key in the datapoint dictionaries that corresponds to the group.

    Returns:
        (List[Dict[str, Any]]): A list of datapoints that belong to the specified group.
    """
    return [dp for dp in datapoints if dp.get(group_key) == group_value]


def group_by_key(data: List[Dict[str, Any]], key: str) -> List[List[Dict[str, Any]]]:
    """
    Group a list of dictionaries by a specified key.

    Args:
        data (List[Dict[str, Any]]): A list of dictionaries to be grouped.
        key (str): The key by which to group the dictionaries.

    Returns:
        (List[List[Dict[str, Any]]]): A list of lists, where each inner list contains
        dictionaries that share the same value for the specified key.
    """

    filtered_data = [item for item in data if key in item]
    sorted_data = sorted(filtered_data, key=lambda x: x[key])

    # Group the sorted data by the specified key
    grouped_data = [
        list(group) for _, group in groupby(sorted_data, key=lambda x: x[key])
    ]
    return grouped_data


def sort_groups_by_datagroup(
    groups: List[List[Dict[str, Any]]], key: str = DATAGROUP_KEY
) -> List[List[Dict[str, Any]]]:
    """
    Sort groups of dictionaries by a specified key using natural sorting.

    Args:
        groups (List[List[Dict[str, Any]]]): A list of groups, where each group is a list of dictionaries.
        key (str): The key by which to sort the groups.

    Returns:
        (List[List[Dict[str, Any]]]): The sorted list of groups.
    """

    def natural_key(group):
        value = group[0].get(key, "")
        parts = re.split(r"(\d+)", value)
        return [int(p) if p.isdigit() else p for p in parts]

    return sorted(groups, key=natural_key)


def groups_to_dataframe(
    groups: List[List[Dict[str, Any]]],
    name_key: str = NAME_KEY,
    value_key: str = VALUE_KEY,
    column_order: List[str] = None,
) -> np.ndarray:
    """
    Convert groups of dictionaries to a pandas DataFrame.

    Args:
        groups (List[List[Dict[str, Any]]]): A list of groups, where each group is a list of dictionaries.
        name_key (str): The key to use for column names.
        value_key (str): The key to use for cell values.

    Returns:
        (np.ndarray): The resulting NumPy array.
    """
    rows = [{item[name_key]: item[value_key] for item in group} for group in groups]
    all_cols = list(dict.fromkeys(col for row in rows for col in row.keys()))
    columns = (
        [c for c in column_order if c in all_cols]
        + [c for c in all_cols if c not in column_order]
        if column_order
        else all_cols
    )
    np_array = np.array(
        [[row.get(col) for col in columns] for row in rows], dtype=object
    )
    np_array = np.where(np_array == None, "", np_array).astype(str)

    return np_array

    # TODO: Flow to return DataFrame
    # return pd.DataFrame(np_array, columns=columns)


def open_json_file(file_path: str) -> Dict[str, Any]:
    """
    Open a JSON file and return its contents as a Python object.

    Args:
        file_path (str): The path to the JSON file.

    Returns:
        (Dict[str, Any]): The contents of the JSON file as a Python object.
    """
    with open(file_path, "r") as f:
        data = json.load(f)
    return data


def validate_key(data: Dict[str, Any], key: str) -> bool:
    """
    Validate that a JSON object contains the required key.

    Args:
        data (Dict[str, Any]): The JSON object to validate.
        key (str): The key to check for in the JSON object.


    Returns:
        bool: True if the JSON object is valid, False otherwise.
    """
    return key in data


def validate_datapoints(json_data: Dict[str, Any]) -> List:
    """
    Validate that the datapoints in a JSON object are in the expected format.

    Args:
        json_data (Dict[str, Any]): The JSON object containing the datapoints.

    Returns:
        (List): The list of datapoints if valid, otherwise raises an error.
    """
    if not validate_key(json_data, DATAPOINTS_KEY):
        raise ValueError(
            f"JSON data does not contain the required key: {DATAPOINTS_KEY}"
        )
    datapoints = json_data[DATAPOINTS_KEY]

    if len(datapoints) == 0:
        raise ValueError("No datapoints found in the JSON data.")

    if not any(validate_key(dp, GROUP_KEY) for dp in datapoints):
        raise ValueError(f"Datapoints do not contain the required key: {GROUP_KEY}")

    return datapoints


def detect_groups(
    datapoints: List[Dict[str, Any]], group_key: str = GROUP_KEY
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Detect unique group values in a list of datapoints.

    Args:
        datapoints (List[Dict[str, Any]]): A list of datapoints to analyze.
        group_key (str): The key in the datapoint dictionaries that corresponds to the group.

    Returns:
        (Dict[str, List[Dict[str, Any]]]): A dictionary where keys are unique group values and values are lists of datapoints belonging to each group.
    """

    groups = defaultdict(list)
    for dp in datapoints:
        group = dp.get(group_key)
        if group:
            groups[group].append(dp)
    return dict(groups)


def extract_table_from_json(
    json_path: str, group: Optional[str], column_order: List[str] = None
) -> pd.DataFrame:
    """
    Extract a table from a JSON object containing datapoints.

    Args:
        json_path (str): The path to the JSON file containing the datapoints.
        group (Optional[str]): The value of the group to filter by.
        column_order (List[str], optional): The order of columns in the resulting DataFrame.

    Returns:
        pd.DataFrame: The extracted table as a pandas DataFrame.
    """
    json_data = open_json_file(json_path)

    datapoints = validate_datapoints(json_data)

    if group is None:
        print(
            "Warning: group is not provided for json-json mode. Attempting to read all Tables in the JSON file."
        )
        groups = detect_groups(datapoints)
        tables = {}
        for group_value, group_datapoints in groups.items():
            grouped_rows = group_by_key(group_datapoints, DATAGROUP_KEY)
            sorted_group = sort_groups_by_datagroup(grouped_rows, key=DATAGROUP_KEY)
            tables[group_value] = groups_to_dataframe(
                sorted_group,
                name_key=NAME_KEY,
                value_key=VALUE_KEY,
                column_order=column_order,
            )
        return tables

    filtered_group = filter_datapoints_by_group(datapoints, group)
    if len(filtered_group) == 0:
        raise ValueError(f"No datapoints found for group: {group}")

    grouped_rows = group_by_key(filtered_group, DATAGROUP_KEY)

    sorted_group = sort_groups_by_datagroup(grouped_rows, key=DATAGROUP_KEY)
    return groups_to_dataframe(
        sorted_group, name_key=NAME_KEY, value_key=VALUE_KEY, column_order=column_order
    )
