"""Finds plug-in classes by their ``object_type`` and ``short_name`` tags."""

import importlib
import pkgutil
from functools import cache

from skbase.lookup import all_objects


def _import_all(package_name: str) -> None:
    """Import every module of a package and fail on the first one that breaks.

    ``all_objects`` skips a module that fails to import and says nothing, so a
    plug-in file with a bad import would vanish from the registry. Importing
    the modules here first turns that into an error that names the file.
    """
    package = importlib.import_module(package_name)

    def fail(name):
        raise ImportError(f"plug-in package {name} failed to import")

    for info in pkgutil.walk_packages(package.__path__, f"{package_name}.", onerror=fail):
        try:
            importlib.import_module(info.name)
        except Exception as exc:
            raise ImportError(f"plug-in module {info.name} failed to import: {exc}") from exc


@cache
def all_of(object_type: str, package_name: str = "corpus_prep") -> dict[str, type]:
    """Return every plug-in class of one kind, keyed by short name."""
    _import_all(package_name)
    found = all_objects(
        package_name=package_name,
        filter_tags={"object_type": object_type},
        return_names=False,
    )
    classes = {}
    for cls in found:
        name = cls.get_class_tag("short_name")
        if name is None:  # a base class
            continue
        if name in classes and classes[name] is not cls:
            raise ValueError(f"two {object_type} classes share the short name {name!r}")
        classes[name] = cls
    return classes


def build(object_type: str, spec, **kwargs):
    """Create a plug-in object from a config entry.

    ``spec`` is a short name, or ``{short_name: {param: value}}`` to pass
    arguments. ``kwargs`` are further arguments the caller supplies.
    """
    if isinstance(spec, str):
        name, params = spec, {}
    else:
        [(name, params)] = spec.items()
    return get(object_type, name)(**params, **kwargs)


def get(object_type: str, short_name: str) -> type:
    """Return the class config names, or fail with the names that exist."""
    classes = all_of(object_type)
    if short_name not in classes:
        raise KeyError(f"no {object_type} named {short_name!r}, found {sorted(classes)}")
    return classes[short_name]
