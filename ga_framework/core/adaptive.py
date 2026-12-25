import numpy as np
from ga_framework.core.population import Population

class AdaptiveRateController () :
    
    def __init__(
        self,
        min_pc: float = 0.6,
        max_pc: float = 0.95,
        min_pm: float = 0.01,
        max_pm: float = 0.2,
    ):
        for name, val in (("min_pc", min_pc), ("max_pc", max_pc), ("min_pm", min_pm), ("max_pm", max_pm)):
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
                raise TypeError(f"{name} must be a number")
        if not (0.0 <= min_pc <= max_pc <= 1.0):
            raise ValueError("Must satisfy 0.0 <= min_pc <= max_pc <= 1.0")
        if not (0.0 <= min_pm <= max_pm <= 1.0):
            raise ValueError("Must satisfy 0.0 <= min_pm <= max_pm <= 1.0")

        self.pc_min = float(min_pc)
        self.pc_max = float(max_pc)
        self.pm_min = float(min_pm)
        self.pm_max = float(max_pm)
        self._initial_std: float | None = None

    def reset(self) -> None:
        self._initial_std = None

    def update(self, population : Population ) -> tuple[float , float] :
      
        fitnesses = np.array(
            [ind.fitness for ind in population.individuals], dtype=np.float64
        )
        current_std = float(np.std(fitnesses))

        if self._initial_std is None:
            self._initial_std = max(current_std, 1e-12)

       
        diversity_ratio = float(np.clip(current_std / self._initial_std, 0.0, 1.0))

        new_pm = float(
            np.clip(
                self.pm_max - diversity_ratio * (self.pm_max - self.pm_min),
                self.pm_min,
                self.pm_max,
            )
        )
        new_pc = float(
            np.clip(
                self.pc_min + diversity_ratio * (self.pc_max - self.pc_min),
                self.pc_min,
                self.pc_max,
            )
        )

        return new_pc, new_pm
