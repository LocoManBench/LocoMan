"""Task identities and deterministic seed namespaces for the fixed evaluation sets."""
import re


# Local numbers follow the original six-category manifest within each category.
# Keep the source IDs explicit: they select the physics goals and random seeds.
TASKS_BY_CATEGORY = {
    "Bimanual-Coordination": ("sonic_0_task14", "sonic_0_task51", "task18", "task30", "task40", "task60"),
    "Long-Horizon-Execution": ("task13", "task38", "task44", "task70", "task71", "task75"),
    "Lower-Body-Control": ("sonic_0_task03", "sonic_0_task05", "task51", "task59", "task76", "task77"),
    "Postural-Adaptation": ("task14", "task15", "task16", "task25", "task31", "task89"),
    "Upper-Body-Manipulation": ("sonic_0_task16", "sonic_0_task17", "task12", "task55", "task66", "task67"),
    "Whole-Body-Coordination": ("sonic_0_task19", "sonic_0_task22", "sonic_0_task37", "sonic_0_task45",
                               "sonic_real_task1", "task39"),
}
SOURCE_TASKS = {f"{category}/task{index}": source for category, tasks in TASKS_BY_CATEGORY.items()
                for index, source in enumerate(tasks, 1)}


def task_source(value):
    source_id = SOURCE_TASKS.get(str(value), str(value))
    match = re.fullmatch(r"(?:(sonic_0|sonic_real)_task|task)?(\d+)", source_id)
    if not match:
        raise ValueError(f"Invalid task name: {value}")
    return match[1] or "sonic_1_1", int(match[2])


def source_task_id(value):
    """ID used by the original scoring code and older result files."""
    source, number = task_source(value)
    if source == "sonic_0":
        return f"sonic_0_task{number:02}"
    if source == "sonic_real":
        return f"sonic_real_task{number}"
    return f"task{number}"


def normalize_task(value):
    if str(value) in SOURCE_TASKS:
        return str(value)
    return source_task_id(value)


def resolve_task(value, available):
    """Select the dataset key, including when reading a release with the original names."""
    name = normalize_task(value)
    if name in available:
        return name
    matches = sorted(key for key in available if key.endswith("/" + name))
    if matches:
        raise ValueError(f"Use a category-qualified task ID for {name}: {', '.join(matches)}")
    source = SOURCE_TASKS.get(name, name)
    for key in available:
        if SOURCE_TASKS.get(key, key) == source:
            return key
    raise ValueError(f"Unknown task in this dataset: {value}")


def task_index(value):
    """Preserve original seeds and reserve distinct ranges for the two other catalogs."""
    source, number = task_source(value)
    return {"sonic_1_1": 0, "sonic_0": 1000, "sonic_real": 2000}[source] + number


def task_sort_key(value):
    category, _, local = str(value).rpartition("/")
    return category, task_index(local)
