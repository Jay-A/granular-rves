"""Shared validation result types."""

from dataclasses import dataclass, field


@dataclass
class ValidationCategory:
    """Validation outcome for one named category."""

    name: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """Whether this category completed without errors."""
        return not self.errors


@dataclass
class ValidationResult:
    """Collect validation outcomes across named categories."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    categories: dict[str, ValidationCategory] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        """Whether validation completed without errors."""
        return not self.errors and all(
            category.valid for category in self.categories.values()
        )

    def add_category(self, name: str) -> ValidationCategory:
        """Get an existing category or create a new one."""
        if name not in self.categories:
            self.categories[name] = ValidationCategory(name=name)

        return self.categories[name]

    def merge(self, other: "ValidationResult") -> None:
        """Merge another validation result, preserving its categories."""
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)

        for name, category in other.categories.items():
            target = self.add_category(name)
            target.errors.extend(category.errors)
            target.warnings.extend(category.warnings)
