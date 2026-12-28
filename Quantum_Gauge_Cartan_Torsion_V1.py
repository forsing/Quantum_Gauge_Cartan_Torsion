# Quantum_Gauge_Cartan_Torsion 



# ================================================================
# Quantum_Gauge_Cartan_Torsion_V1.py
# ================================================================
#
# Quantum Gauge Theory
# Elie Cartan Torsion
# Discrete U(1) Connection
# Parallel Transport
# Wilson Plaquette Holonomy
# Translational Closure Defect
# Quantum Conditional Memory
# Qiskit Statevector
# Exact Cyclic Transfer Distribution
# Exact Constrained Global MAP
#
# Python 3.11
# Qiskit 1.4.4
# Apple M1 Pro
# 16 GB RAM
#
# ================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import random

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


# ================================================================
# REPRODUCIBILITY
# ================================================================

random.seed(39)
np.random.seed(39)


# ================================================================
# CSV FILES
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ================================================================
# CONFIGURATION
# ================================================================

N = 39
K = 7

LOCAL_QUBITS = 3
ADDRESS_QUBITS = 6
TOTAL_QUBITS = 9

LOCAL_DIM = 1 << LOCAL_QUBITS
ADDRESS_DIM = 1 << ADDRESS_QUBITS

MAX_RUN = 4

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

BATCH_SIZE = 256

EPS = 1.0e-14

DETAILS = False
RUN_INTERNAL_CHECKS = True

SEPARATOR = "=" * 66

INDEX = np.arange(N, dtype=np.int64)
PATTERNS = np.arange(LOCAL_DIM, dtype=np.int64)

# Local computational basis
#
# pattern = 4*a + 2*b + c
#
# a = occupation at i
# b = occupation at i+1
# c = occupation at i+2

BIT_A = ((PATTERNS >> 2) & 1).astype(np.float64)
BIT_B = ((PATTERNS >> 1) & 1).astype(np.float64)
BIT_C = (PATTERNS & 1).astype(np.float64)

SPIN_A = 2.0 * BIT_A - 1.0
SPIN_B = 2.0 * BIT_B - 1.0
SPIN_C = 2.0 * BIT_C - 1.0

LOCAL_CHARGE = (
    SPIN_A - SPIN_B
) / 2.0

LOCAL_CURRENT = (
    SPIN_B - SPIN_C
) / 2.0

LOCAL_CURVATURE = (
    SPIN_A - 2.0 * SPIN_B + SPIN_C
) / 4.0

LOCAL_ORIENTATION = (
    SPIN_A * SPIN_B * SPIN_C
)

LOCAL_PAIR = (
    SPIN_A * SPIN_C
)


# ================================================================
# PARAMETERS
# ================================================================

@dataclass(frozen=True)
class Parameters:

    phase_gain: float
    torsion_gain: float
    measurement: float
    mixing: float


PARAMETERS = (
    Parameters(0.35, 0.30, 0.025, 0.24),
    Parameters(0.60, 0.45, 0.045, 0.36),
    Parameters(0.85, 0.70, 0.065, 0.48),
    Parameters(1.10, 0.90, 0.085, 0.60),
)


@dataclass
class Geometry:

    holonomy: np.ndarray
    torsion_real: np.ndarray
    torsion_imag: np.ndarray
    torsion_norm: np.ndarray
    transported_phase: np.ndarray


@dataclass
class Result:

    path: Path
    validation_nll: float
    test_nll: float
    numbers: tuple
    parameters: Parameters
    factors: np.ndarray
    log_partition: float
    map_log_probability: float
    history_size: int


# ================================================================
# BASIC CHECKS
# ================================================================

def require(condition, message):

    if not bool(condition):
        raise RuntimeError(message)


def finite_array(values, name):

    require(
        np.all(np.isfinite(values)),
        f"Neispravne numericke vrednosti: {name}"
    )


def normalize_rows(values):

    norms = np.linalg.norm(
        values,
        axis=1,
        keepdims=True
    )

    require(
        np.all(norms > EPS),
        "Kvantna memorija ima nultu normu."
    )

    result = values / norms

    finite_array(
        result,
        "normalizovana kvantna memorija"
    )

    return result


def format_numbers(numbers):

    return " ".join(
        f"{int(number):02d}"
        for number in numbers
    )


# ================================================================
# CSV INPUT
# ================================================================

def read_csv(path):

    require(
        path.is_file(),
        f"CSV nije pronadjen: {path}"
    )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as source:

        for line_number, line in enumerate(source, start=1):

            line = line.strip()

            if not line:
                continue

            line = line.replace(",", " ")
            line = line.replace(";", " ")
            line = line.replace("\t", " ")
            line = line.replace("|", " ")

            fields = line.split()

            require(
                len(fields) == K,
                (
                    f"{path.name}, red {line_number}: "
                    f"ocekujem {K} brojeva, dobijeno {len(fields)}."
                )
            )

            try:

                values = tuple(
                    int(field)
                    for field in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            require(
                len(set(values)) == K,
                f"{path.name}, red {line_number}: duplikati."
            )

            require(
                min(values) >= 1 and max(values) <= N,
                f"{path.name}, red {line_number}: broj van opsega."
            )

            rows.append(
                tuple(sorted(values))
            )

    require(
        len(rows) >= 100,
        f"Nedovoljno istorijskih kola: {path.name}"
    )

    return np.asarray(
        rows,
        dtype=np.int64
    )


def occupancy_history(draws):

    history = np.zeros(
        (len(draws), N),
        dtype=np.float64
    )

    history[
        np.arange(len(draws))[:, None],
        draws - 1
    ] = 1.0

    require(
        np.all(history.sum(axis=1) == K),
        "Neispravna reprezentacija istorije."
    )

    return history


def local_patterns(occupation):

    x = np.asarray(
        occupation,
        dtype=np.int64
    )

    return (
        4 * x
        + 2 * np.roll(x, -1)
        + np.roll(x, -2)
    )


# ================================================================
# DISCRETE CARTAN GEOMETRY
# ================================================================
#
# Each number is a site on a cyclic discrete lattice.
#
# Spatial connection:
#
#   U_i(t)
#
# Temporal connection:
#
#   V_i(t)
#
# Plaquette:
#
#   V_i(t)
#   U_i(t+1)
#   conjugate(V_{i+1}(t))
#   conjugate(U_i(t))
#
# Its argument measures discrete U(1) holonomy.
#
# The translational part compares two transported paths.
#
# This is a discrete geometric adaptation for prediction.
# ================================================================

def spatial_connection(x):

    right = np.roll(x, -1)
    left = np.roll(x, 1)

    first = right - x

    second = (
        right - 2.0 * x + left
    )

    angle = (
        0.67 * first
        + 0.23 * second
    )

    return np.exp(
        1j * angle
    )


def temporal_connection(previous, current):

    velocity = current - previous

    right = np.roll(velocity, -1)
    left = np.roll(velocity, 1)

    orientation = (
        current * np.roll(previous, -1)
        - previous * np.roll(current, -1)
    )

    angle = (
        0.79 * velocity
        + 0.29 * (right - left)
        + 0.43 * orientation
    )

    return np.exp(
        1j * angle
    )


def spatial_coframe(x):

    right = np.roll(x, -1)
    left = np.roll(x, 1)

    real = (
        1.0
        + 0.20 * (x + right)
    )

    imaginary = (
        0.45 * (right - x)
        + 0.15 * (x - left)
    )

    return real + 1j * imaginary


def temporal_coframe(previous, current):

    delta = current - previous

    real = (
        0.55 * delta
        + 0.20 * np.roll(delta, -1)
    )

    imaginary = (
        1.0
        + 0.25 * (previous + current)
    )

    return real + 1j * imaginary


def plaquette_holonomy(
    spatial_old,
    spatial_new,
    temporal
):

    return (
        temporal
        * spatial_new
        * np.conjugate(
            np.roll(temporal, -1)
        )
        * np.conjugate(spatial_old)
    )


def closure_defect(
    spatial_old,
    temporal,
    frame_old,
    frame_new,
    frame_time
):

    # Path 1
    # Temporal edge followed by spatial edge.

    path_time_space = (
        frame_time
        + np.conjugate(temporal) * frame_new
    )

    # Path 2
    # Spatial edge followed by temporal edge.

    path_space_time = (
        frame_old
        + np.conjugate(spatial_old)
        * np.roll(frame_time, -1)
    )

    return (
        path_time_space
        - path_space_time
    )


def build_geometry(previous, current):

    spatial_old = spatial_connection(previous)

    spatial_new = spatial_connection(current)

    temporal = temporal_connection(
        previous,
        current
    )

    frame_old = spatial_coframe(previous)

    frame_new = spatial_coframe(current)

    frame_time = temporal_coframe(
        previous,
        current
    )

    loop = plaquette_holonomy(
        spatial_old,
        spatial_new,
        temporal
    )

    torsion = closure_defect(
        spatial_old,
        temporal,
        frame_old,
        frame_new,
        frame_time
    )

    # Local coframe supplies a reference direction.
    # This removes an arbitrary common local phase.

    reference = (
        frame_old
        / np.maximum(
            np.abs(frame_old),
            EPS
        )
    )

    relative_torsion = (
        torsion
        * np.conjugate(reference)
    )

    transported = (
        np.conjugate(temporal)
        * frame_new
        * np.conjugate(frame_old)
    )

    holonomy = np.angle(loop)

    torsion_real = np.tanh(
        relative_torsion.real
    )

    torsion_imag = np.tanh(
        relative_torsion.imag
    )

    torsion_norm = np.tanh(
        np.abs(relative_torsion)
    )

    transported_phase = np.angle(
        transported
    )

    finite_array(
        holonomy,
        "holonomija"
    )

    finite_array(
        torsion_real,
        "realna torzija"
    )

    finite_array(
        torsion_imag,
        "imaginarna torzija"
    )

    return Geometry(
        holonomy=holonomy,
        torsion_real=torsion_real,
        torsion_imag=torsion_imag,
        torsion_norm=torsion_norm,
        transported_phase=transported_phase
    )


def geometry_history(history):

    result = []

    for t in range(len(history)):

        if t == 0:

            previous = history[0]

        else:

            previous = history[t - 1]

        current = history[t]

        result.append(
            build_geometry(
                previous,
                current
            )
        )

    return result


# ================================================================
# QUANTUM PHASE GENERATOR
# ================================================================

def cartan_phase(geometry, parameters):

    holonomy = geometry.holonomy[:, None]

    torsion_real = geometry.torsion_real[:, None]

    torsion_imag = geometry.torsion_imag[:, None]

    torsion_norm = geometry.torsion_norm[:, None]

    transport = geometry.transported_phase[:, None]

    curvature_phase = (
        holonomy * LOCAL_CHARGE[None, :]
        + 0.50
        * np.sin(holonomy)
        * LOCAL_CURVATURE[None, :]
    )

    translation_phase = (
        torsion_real * LOCAL_CURRENT[None, :]
        + torsion_imag * LOCAL_PAIR[None, :]
        + 0.50
        * torsion_norm
        * LOCAL_ORIENTATION[None, :]
    )

    parallel_phase = (
        transport
        * (
            SPIN_A[None, :]
            - SPIN_C[None, :]
        )
        / 2.0
    )

    phase = (
        parameters.phase_gain * curvature_phase
        + parameters.torsion_gain * translation_phase
        + 0.35
        * parameters.phase_gain
        * parallel_phase
    )

    finite_array(
        phase,
        "Cartan faza"
    )

    return phase


# ================================================================
# QISKIT QUANTUM CIRCUIT
# ================================================================
#
# Six address qubits distinguish the 39 local memories.
# Three working qubits describe eight occupation patterns.
#
# Qiskit evolves all active addresses coherently.
#
# The conditional amplitudes are recovered from the joint
# statevector after quantum interference.
# ================================================================

def build_interference_circuit(mixing):

    circuit = QuantumCircuit(
        LOCAL_QUBITS,
        name="CartanInterference"
    )

    circuit.ry(
        mixing,
        0
    )

    circuit.rx(
        -0.73 * mixing,
        1
    )

    circuit.ry(
        0.61 * mixing,
        2
    )

    circuit.rzz(
        0.47 * mixing,
        0,
        1
    )

    circuit.rxx(
        0.53 * mixing,
        1,
        2
    )

    circuit.rzz(
        -0.37 * mixing,
        0,
        2
    )

    circuit.rx(
        0.41 * mixing,
        0
    )

    circuit.ry(
        -0.67 * mixing,
        1
    )

    circuit.rx(
        0.59 * mixing,
        2
    )

    return circuit


def initial_quantum_memory(first_draw):

    initial = QuantumCircuit(
        LOCAL_QUBITS
    )

    initial.ry(
        0.91,
        0
    )

    initial.ry(
        0.83,
        1
    )

    initial.ry(
        0.97,
        2
    )

    initial.rzz(
        0.31,
        0,
        1
    )

    initial.rxx(
        0.27,
        1,
        2
    )

    base = Statevector.from_instruction(
        initial
    ).data

    patterns = local_patterns(
        first_draw
    )

    indices = np.bitwise_xor(
        patterns[:, None],
        PATTERNS[None, :]
    )

    memory = base[indices].copy()

    return normalize_rows(memory)


def measurement_table(strength):

    bits = np.column_stack(
        (
            BIT_A,
            BIT_B,
            BIT_C
        )
    )

    distance = np.sum(
        np.abs(
            bits[:, None, :]
            - bits[None, :, :]
        ),
        axis=2
    )

    # Positive weak quantum measurement.
    #
    # Each outcome defines a diagonal Kraus operator.

    likelihood = np.exp(
        -strength * distance
    )

    likelihood /= likelihood.sum(
        axis=0,
        keepdims=True
    )

    table = np.sqrt(
        likelihood
    )

    require(
        np.allclose(
            np.sum(table * table, axis=0),
            1.0,
            atol=1.0e-12
        ),
        "Kraus operatori nisu kompletni."
    )

    return table


# ================================================================
# QUANTUM CONDITIONAL MEMORY
# ================================================================

class QuantumCartanMemory:

    def __init__(
        self,
        first_draw,
        parameters
    ):

        self.parameters = parameters

        self.memory = initial_quantum_memory(
            first_draw
        )

        self.circuit = build_interference_circuit(
            parameters.mixing
        )

        self.measurements = measurement_table(
            parameters.measurement
        )

        self.scale = np.sqrt(
            float(N)
        )

        self.steps = 0

    def evolve(self, geometry):

        phase = cartan_phase(
            geometry,
            self.parameters
        )

        # Diagonal unitary parallel transport.
        #
        # These are quantum amplitudes.
        # Multiplication by exp(i*phase) preserves the norm.

        transported = (
            self.memory
            * np.exp(1j * phase)
        )

        register = np.zeros(
            (ADDRESS_DIM, LOCAL_DIM),
            dtype=np.complex128
        )

        register[:N] = (
            transported / self.scale
        )

        state = Statevector(
            register.reshape(-1)
        )

        # Actual Qiskit evolution in the predictive path.

        evolved = state.evolve(
            self.circuit,
            qargs=[0, 1, 2]
        )

        amplitudes = (
            np.asarray(evolved.data)
            .reshape(ADDRESS_DIM, LOCAL_DIM)
        )

        if self.steps % 128 == 0:

            total_norm = np.sum(
                np.abs(amplitudes) ** 2
            )

            require(
                np.isclose(
                    total_norm,
                    1.0,
                    atol=2.0e-11
                ),
                "Qiskit stanje nije normalizovano."
            )

            inactive_mass = np.sum(
                np.abs(amplitudes[N:]) ** 2
            )

            require(
                inactive_mass < 1.0e-12,
                "Amplituda je presla u neaktivan registar."
            )

        self.memory = normalize_rows(
            amplitudes[:N].copy()
        )

        self.steps += 1

        return self.memory.copy()

    def predictive_factors(self):

        # Born probabilities from Qiskit amplitudes.

        probabilities = np.abs(
            self.memory
        ) ** 2

        # The physical measurement channel produces the
        # probability of observing each local occupation pattern.

        factors = probabilities @ (
            self.measurements ** 2
        ).T

        require(
            np.all(factors > 0.0),
            "Nulta lokalna prediktivna verovatnoca."
        )

        require(
            np.allclose(
                factors.sum(axis=1),
                1.0,
                atol=2.0e-12
            ),
            "Lokalna Born raspodela nije normalizovana."
        )

        # Multiplication by a common local constant cancels
        # exactly in the global partition function.

        return LOCAL_DIM * factors

    def assimilate(self, observed):

        patterns = local_patterns(
            observed
        )

        kraus = self.measurements[
            patterns
        ]

        posterior = (
            self.memory * kraus
        )

        self.memory = normalize_rows(
            posterior
        )


# ================================================================
# JOINT DISTRIBUTION
# ================================================================
#
# Let x be a binary occupation vector.
#
# sum(x) = 7
#
# F_i(a,b,c) is obtained from quantum amplitudes.
#
# Joint unnormalized mass:
#
# product_i F_i(x_i, x_{i+1}, x_{i+2})
#
# Indices are cyclic.
#
# The normalization sums over every legal seven-element
# subset of {1,...,39}.
#
# Historical likelihood includes all combinations.
#
# Maximum run restriction is applied only to NEXT decoding.
# ================================================================

def exact_log_partition_batch(factors, cardinality):

    factors = np.asarray(
        factors,
        dtype=np.float64
    )

    require(
        factors.ndim == 3,
        "Pogresna dimenzija transfer faktora."
    )

    batch, sites, dimension = factors.shape

    require(
        dimension == 8,
        "Potreban je lokalni prostor dimenzije osam."
    )

    require(
        0 <= cardinality <= sites,
        "Neispravan kardinalitet."
    )

    require(
        np.all(factors > 0.0),
        "Transfer faktori moraju biti pozitivni."
    )

    # dp[batch, initial_pair, current_pair, count]
    #
    # Transition:
    #
    # (a,b) -> (b,c)
    #
    # Each transition contributes occupation c.

    dp = np.zeros(
        (batch, 4, 4, cardinality + 1),
        dtype=np.float64
    )

    for state in range(4):

        dp[:, state, state, 0] = 1.0

    accumulated_log_scale = np.zeros(
        batch,
        dtype=np.float64
    )

    for site in range(sites):

        following = np.zeros_like(dp)

        for b in range(2):

            source_zero = b
            source_one = 2 + b

            target_zero = 2 * b
            target_one = 2 * b + 1

            p000 = factors[
                :,
                site,
                2 * source_zero
            ][:, None, None]

            p100 = factors[
                :,
                site,
                2 * source_one
            ][:, None, None]

            following[:, :, target_zero, :] = (
                dp[:, :, source_zero, :] * p000
                + dp[:, :, source_one, :] * p100
            )

            if cardinality > 0:

                p001 = factors[
                    :,
                    site,
                    2 * source_zero + 1
                ][:, None, None]

                p101 = factors[
                    :,
                    site,
                    2 * source_one + 1
                ][:, None, None]

                following[:, :, target_one, 1:] = (
                    dp[:, :, source_zero, :-1] * p001
                    + dp[:, :, source_one, :-1] * p101
                )

        scale = np.max(
            following,
            axis=(1, 2, 3)
        )

        require(
            np.all(scale > 0.0),
            "Transfer matrica ima nultu normu."
        )

        dp = (
            following
            / scale[:, None, None, None]
        )

        accumulated_log_scale += np.log(
            scale
        )

    # Closed paths return to the initial pair.

    partition = np.zeros(
        batch,
        dtype=np.float64
    )

    for state in range(4):

        partition += dp[
            :,
            state,
            state,
            cardinality
        ]

    require(
        np.all(partition > 0.0),
        "Globalna particiona funkcija je nula."
    )

    result = (
        np.log(partition)
        + accumulated_log_scale
    )

    finite_array(
        result,
        "log particione funkcije"
    )

    return result


def exact_log_partition(factors, cardinality):

    return float(
        exact_log_partition_batch(
            factors[None, :, :],
            cardinality
        )[0]
    )


def configuration_log_mass(
    factors,
    occupation
):

    patterns = local_patterns(
        occupation
    )

    selected = factors[
        np.arange(len(occupation)),
        patterns
    ]

    return float(
        np.log(selected).sum()
    )


def batch_negative_log_likelihood(
    factors,
    targets,
    cardinality
):

    targets = np.asarray(
        targets,
        dtype=np.int64
    )

    patterns = (
        4 * targets
        + 2 * np.roll(
            targets,
            -1,
            axis=1
        )
        + np.roll(
            targets,
            -2,
            axis=1
        )
    )

    rows = np.arange(
        len(targets)
    )[:, None]

    sites = np.arange(
        targets.shape[1]
    )[None, :]

    selected = factors[
        rows,
        sites,
        patterns
    ]

    log_mass = np.sum(
        np.log(selected),
        axis=1
    )

    log_partition = exact_log_partition_batch(
        factors,
        cardinality
    )

    nll = (
        log_partition
        - log_mass
    )

    finite_array(
        nll,
        "NLL"
    )

    require(
        np.all(nll >= -1.0e-9),
        "Dobijena je negativna NLL vrednost."
    )

    return nll


# ================================================================
# EXACT GLOBAL MAP
# ================================================================
#
# Global maximum with a cyclic three-site quantum potential.
#
# State:
#
# - first two occupations
# - current last two occupations
# - accumulated cardinality
# - current consecutive run
#
# The final two cyclic potentials close the lattice.
#
# The restriction on consecutive numbers is linear in 1..39.
# Number 39 and number 1 are not consecutive lottery numbers.
# ================================================================

def better_candidate(
    score,
    numbers,
    previous
):

    if previous is None:
        return True

    previous_score, previous_numbers = previous

    if score > previous_score:
        return True

    if score == previous_score:
        return numbers < previous_numbers

    return False


def exact_global_map(
    factors,
    cardinality,
    max_run
):

    factors = np.asarray(
        factors,
        dtype=np.float64
    )

    sites = factors.shape[0]

    require(
        sites >= 3,
        "Premalo cvorova za ciklicni MAP."
    )

    require(
        np.all(factors > 0.0),
        "MAP zahteva pozitivne faktore."
    )

    log_factors = np.log(
        factors
    )

    global_best = None

    for first in range(2):

        for second in range(2):

            used = first + second

            if used > cardinality:
                continue

            if second == 0:

                run = 0

            elif first == 1:

                run = 2

            else:

                run = 1

            if run > max_run:
                continue

            numbers = ()

            if first:
                numbers += (1,)

            if second:
                numbers += (2,)

            initial_state = (
                first,
                second,
                used,
                run
            )

            states = {
                initial_state: (
                    0.0,
                    numbers
                )
            }

            for position in range(2, sites):

                following = {}

                remaining = (
                    sites - position - 1
                )

                for state, record in states.items():

                    a, b, count, current_run = state

                    score, selected = record

                    for c in range(2):

                        new_count = count + c

                        if new_count > cardinality:
                            continue

                        if new_count + remaining < cardinality:
                            continue

                        if c:

                            new_run = current_run + 1

                        else:

                            new_run = 0

                        if new_run > max_run:
                            continue

                        pattern = (
                            4 * a + 2 * b + c
                        )

                        new_score = (
                            score
                            + log_factors[
                                position - 2,
                                pattern
                            ]
                        )

                        if c:

                            new_selected = (
                                selected
                                + (position + 1,)
                            )

                        else:

                            new_selected = selected

                        new_state = (
                            b,
                            c,
                            new_count,
                            new_run
                        )

                        previous = following.get(
                            new_state
                        )

                        if better_candidate(
                            new_score,
                            new_selected,
                            previous
                        ):

                            following[new_state] = (
                                new_score,
                                new_selected
                            )

                states = following

            for state, record in states.items():

                a, b, count, current_run = state

                if count != cardinality:
                    continue

                score, selected = record

                closing_first = (
                    4 * a + 2 * b + first
                )

                closing_second = (
                    4 * b + 2 * first + second
                )

                total_score = (
                    score
                    + log_factors[
                        sites - 2,
                        closing_first
                    ]
                    + log_factors[
                        sites - 1,
                        closing_second
                    ]
                )

                if better_candidate(
                    total_score,
                    selected,
                    global_best
                ):

                    global_best = (
                        total_score,
                        selected
                    )

    require(
        global_best is not None,
        "Nije pronadjena dozvoljena MAP kombinacija."
    )

    return (
        global_best[1],
        float(global_best[0])
    )


# ================================================================
# NEXT VALIDATION
# ================================================================

def longest_run(numbers):

    best = 0
    current = 0
    previous = None

    for value in numbers:

        if (
            previous is not None
            and value == previous + 1
        ):

            current += 1

        else:

            current = 1

        best = max(
            best,
            current
        )

        previous = value

    return best


def validate_next(numbers):

    require(
        len(numbers) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(numbers)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        all(
            1 <= int(number) <= N
            for number in numbers
        ),
        "NEXT je van opsega."
    )

    require(
        tuple(sorted(numbers)) == tuple(numbers),
        "NEXT nije sortiran."
    )

    require(
        longest_run(numbers) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )


# ================================================================
# CHRONOLOGICAL QUANTUM LEARNING
# ================================================================
#
# At step t:
#
# 1. History through t is known.
# 2. Geometry through t is constructed.
# 3. Quantum amplitudes predict t+1.
# 4. The target t+1 is evaluated.
# 5. Only then is t+1 assimilated.
#
# No future outcome enters its own prediction.
# ================================================================

def evolve_history(
    history,
    geometries,
    parameters,
    stop,
    score_start,
    score_stop,
    produce_next=False
):

    require(
        1 <= stop <= len(history),
        "Neispravna granica istorije."
    )

    require(
        1 <= score_start <= score_stop <= stop,
        "Neispravne granice ocenjivanja."
    )

    model = QuantumCartanMemory(
        history[0],
        parameters
    )

    factor_buffer = []
    target_buffer = []

    losses = []

    def flush():

        if not factor_buffer:
            return

        batch_factors = np.stack(
            factor_buffer,
            axis=0
        )

        batch_targets = np.stack(
            target_buffer,
            axis=0
        )

        batch_losses = batch_negative_log_likelihood(
            batch_factors,
            batch_targets,
            K
        )

        losses.extend(
            batch_losses.tolist()
        )

        factor_buffer.clear()
        target_buffer.clear()

    for t in range(stop - 1):

        model.evolve(
            geometries[t]
        )

        target_index = t + 1

        if score_start <= target_index < score_stop:

            predicted_factors = model.predictive_factors()

            factor_buffer.append(
                predicted_factors
            )

            target_buffer.append(
                history[target_index]
            )

            if len(factor_buffer) >= BATCH_SIZE:
                flush()

        # The observed draw enters memory only after prediction.

        model.assimilate(
            history[target_index]
        )

    flush()

    expected_size = (
        score_stop - score_start
    )

    require(
        len(losses) == expected_size,
        "Nedostaju hronoloske NLL vrednosti."
    )

    if losses:

        mean_nll = float(
            np.mean(losses)
        )

    else:

        mean_nll = None

    next_factors = None

    if produce_next:

        model.evolve(
            geometries[stop - 1]
        )

        next_factors = model.predictive_factors()

    return (
        mean_nll,
        next_factors
    )


def chronological_boundaries(size):

    train_end = int(
        size * TRAIN_RATIO
    )

    validation_end = int(
        size * (
            TRAIN_RATIO + VALIDATION_RATIO
        )
    )

    require(
        1 < train_end < validation_end < size,
        "Neispravna hronoloska podela."
    )

    return train_end, validation_end


def select_parameters(
    history,
    geometries
):

    size = len(history)

    train_end, validation_end = chronological_boundaries(
        size
    )

    best_parameters = None
    best_validation = np.inf

    for parameters in PARAMETERS:

        validation_nll, _ = evolve_history(
            history=history,
            geometries=geometries,
            parameters=parameters,
            stop=validation_end,
            score_start=train_end,
            score_stop=validation_end,
            produce_next=False
        )

        require(
            np.isfinite(validation_nll),
            "Neispravan validacioni rezultat."
        )

        if DETAILS:

            print(
                "PARAMETRI",
                parameters,
                f"NLL {validation_nll:.8f}"
            )

        if validation_nll < best_validation:

            best_validation = validation_nll

            best_parameters = parameters

    require(
        best_parameters is not None,
        "Izbor parametara nije uspeo."
    )

    return (
        best_parameters,
        float(best_validation)
    )


# ================================================================
# EXACT MATHEMATICAL CHECKS
# ================================================================

def brute_force_check(
    factors,
    cardinality,
    max_run
):

    sites = len(factors)

    mass = 0.0

    best_score = -np.inf
    best_numbers = None

    for selected in combinations(
        range(sites),
        cardinality
    ):

        occupation = np.zeros(
            sites,
            dtype=np.int64
        )

        occupation[
            list(selected)
        ] = 1

        log_mass = configuration_log_mass(
            factors,
            occupation
        )

        mass += np.exp(
            log_mass
        )

        numbers = tuple(
            value + 1
            for value in selected
        )

        if longest_run(numbers) > max_run:
            continue

        if best_numbers is None:

            best_score = log_mass
            best_numbers = numbers

        elif log_mass > best_score:

            best_score = log_mass
            best_numbers = numbers

        elif (
            log_mass == best_score
            and numbers < best_numbers
        ):

            best_numbers = numbers

    return (
        float(np.log(mass)),
        best_numbers,
        float(best_score)
    )


def check_partition_and_map():

    for sites, cardinality, max_run in (
        (6, 0, 4),
        (6, 1, 4),
        (7, 3, 2),
        (9, 4, 3),
        (10, 5, 4),
        (11, 7, 4)
    ):

        row = np.arange(
            sites,
            dtype=np.float64
        )[:, None]

        column = np.arange(
            8,
            dtype=np.float64
        )[None, :]

        factors = np.exp(
            0.27
            * np.sin(
                (row + 1.0)
                * (column + 2.0)
                * 0.37
            )
            + 0.13
            * np.cos(
                (row + 3.0)
                * (column + 1.0)
                * 0.29
            )
        )

        expected_z, expected_numbers, expected_score = (
            brute_force_check(
                factors,
                cardinality,
                max_run
            )
        )

        computed_z = exact_log_partition(
            factors,
            cardinality
        )

        computed_numbers, computed_score = exact_global_map(
            factors,
            cardinality,
            max_run
        )

        require(
            np.isclose(
                expected_z,
                computed_z,
                atol=1.0e-10,
                rtol=1.0e-10
            ),
            "Transfer normalizacija nije jednaka enumeraciji."
        )

        require(
            np.isclose(
                expected_score,
                computed_score,
                atol=1.0e-10,
                rtol=1.0e-10
            ),
            "Globalni MAP nije jednak enumeraciji."
        )

        require(
            computed_numbers == expected_numbers,
            "MAP kombinacija se razlikuje od enumeracije."
        )


def check_neutral_partition():

    import math

    factors = np.ones(
        (N, 8),
        dtype=np.float64
    )

    observed = exact_log_partition(
        factors,
        K
    )

    expected = np.log(
        float(math.comb(N, K))
    )

    require(
        np.isclose(
            observed,
            expected,
            atol=1.0e-11
        ),
        "Granicna kombinatorna normalizacija nije ispravna."
    )


def check_gauge_invariance():

    position = np.arange(
        N,
        dtype=np.float64
    )

    previous = (
        position % 6 == 0
    ).astype(np.float64)

    current = (
        (position + 2) % 6 == 0
    ).astype(np.float64)

    old_link = spatial_connection(
        previous
    )

    new_link = spatial_connection(
        current
    )

    time_link = temporal_connection(
        previous,
        current
    )

    frame_old = spatial_coframe(
        previous
    )

    frame_new = spatial_coframe(
        current
    )

    frame_time = temporal_coframe(
        previous,
        current
    )

    gauge_old = np.exp(
        1j * (
            0.37 * np.sin(position)
            + 0.11 * position
        )
    )

    gauge_new = np.exp(
        1j * (
            0.29 * np.cos(position)
            - 0.07 * position
        )
    )

    transformed_old = (
        np.roll(gauge_old, -1)
        * old_link
        * np.conjugate(gauge_old)
    )

    transformed_new = (
        np.roll(gauge_new, -1)
        * new_link
        * np.conjugate(gauge_new)
    )

    transformed_time = (
        gauge_new
        * time_link
        * np.conjugate(gauge_old)
    )

    original_loop = plaquette_holonomy(
        old_link,
        new_link,
        time_link
    )

    transformed_loop = plaquette_holonomy(
        transformed_old,
        transformed_new,
        transformed_time
    )

    require(
        np.allclose(
            original_loop,
            transformed_loop,
            atol=1.0e-11
        ),
        "U(1) holonomija nije gauge invarijantna."
    )

    original_torsion = closure_defect(
        old_link,
        time_link,
        frame_old,
        frame_new,
        frame_time
    )

    transformed_torsion = closure_defect(
        transformed_old,
        transformed_time,
        gauge_old * frame_old,
        gauge_new * frame_new,
        gauge_old * frame_time
    )

    require(
        np.allclose(
            transformed_torsion,
            gauge_old * original_torsion,
            atol=1.0e-11
        ),
        "Translacioni defekt nije gauge kovarijantan."
    )

    original_relative = (
        original_torsion
        * np.conjugate(frame_old)
        / np.abs(frame_old)
    )

    transformed_frame = (
        gauge_old * frame_old
    )

    transformed_relative = (
        transformed_torsion
        * np.conjugate(transformed_frame)
        / np.abs(transformed_frame)
    )

    require(
        np.allclose(
            original_relative,
            transformed_relative,
            atol=1.0e-11
        ),
        "Relativna torzija nije gauge invarijantna."
    )


def check_flat_geometry():

    empty = np.zeros(
        N,
        dtype=np.float64
    )

    geometry = build_geometry(
        empty,
        empty
    )

    require(
        np.max(
            np.abs(geometry.holonomy)
        ) < 1.0e-12,
        "Ravna veza ima nenultu holonomiju."
    )

    require(
        np.max(
            np.abs(geometry.torsion_norm)
        ) < 1.0e-12,
        "Ravna geometrija ima nenultu torziju."
    )


def check_quantum_prediction():

    first = np.zeros(
        N,
        dtype=np.float64
    )

    second = np.zeros(
        N,
        dtype=np.float64
    )

    first[
        [0, 5, 11, 17, 24, 30, 38]
    ] = 1.0

    second[
        [2, 7, 13, 19, 23, 32, 35]
    ] = 1.0

    parameters = PARAMETERS[2]

    first_model = QuantumCartanMemory(
        first,
        parameters
    )

    second_model = QuantumCartanMemory(
        first,
        parameters
    )

    geometry = build_geometry(
        first,
        second
    )

    flat = np.zeros(
        N,
        dtype=np.float64
    )

    zero_geometry = Geometry(
        holonomy=flat.copy(),
        torsion_real=flat.copy(),
        torsion_imag=flat.copy(),
        torsion_norm=flat.copy(),
        transported_phase=flat.copy()
    )

    first_model.evolve(
        geometry
    )

    second_model.evolve(
        zero_geometry
    )

    first_factors = first_model.predictive_factors()

    second_factors = second_model.predictive_factors()

    require(
        np.max(
            np.abs(first_factors - second_factors)
        ) > 1.0e-10,
        "Geometrijske kvantne faze ne uticu na predikciju."
    )

    first_model.assimilate(
        second
    )

    first_model.evolve(
        build_geometry(second, first)
    )

    factors = first_model.predictive_factors()

    require(
        np.all(factors > 0.0),
        "Neispravna kvantna prediktivna raspodela."
    )

    norms = np.sum(
        np.abs(first_model.memory) ** 2,
        axis=1
    )

    require(
        np.allclose(
            norms,
            1.0,
            atol=1.0e-11
        ),
        "Kvantna memorija nije normalizovana."
    )

    numbers, score = exact_global_map(
        factors,
        K,
        MAX_RUN
    )

    validate_next(
        numbers
    )

    occupation = np.zeros(
        N,
        dtype=np.int64
    )

    occupation[
        np.asarray(numbers) - 1
    ] = 1

    direct_score = configuration_log_mass(
        factors,
        occupation
    )

    require(
        np.isclose(
            score,
            direct_score,
            atol=1.0e-10
        ),
        "Direktna i MAP masa se razlikuju."
    )

    log_z = exact_log_partition(
        factors,
        K
    )

    require(
        score <= log_z + 1.0e-10,
        "MAP verovatnoca je veca od jedan."
    )


def run_internal_checks():

    check_flat_geometry()

    check_gauge_invariance()

    check_neutral_partition()

    check_partition_and_map()

    check_quantum_prediction()


# ================================================================
# PROCESS ONE CSV
# ================================================================

def process_file(path):

    draws = read_csv(
        path
    )

    history = occupancy_history(
        draws
    )

    geometries = geometry_history(
        history
    )

    size = len(history)

    _, validation_end = chronological_boundaries(
        size
    )

    # Parameter selection uses validation only.

    parameters, validation_nll = select_parameters(
        history,
        geometries
    )

    # Independent chronological test.
    #
    # The quantum memory is rebuilt from the first draw.
    # The selected parameters remain fixed.
    #
    # Every known transition is assimilated before NEXT.

    test_nll, factors = evolve_history(
        history=history,
        geometries=geometries,
        parameters=parameters,
        stop=size,
        score_start=validation_end,
        score_stop=size,
        produce_next=True
    )

    require(
        factors is not None,
        "NEXT faktori nisu izracunati."
    )

    require(
        np.isfinite(test_nll),
        "Neispravan test rezultat."
    )

    log_partition = exact_log_partition(
        factors,
        K
    )

    numbers, map_log_mass = exact_global_map(
        factors,
        K,
        MAX_RUN
    )

    validate_next(
        numbers
    )

    occupation = np.zeros(
        N,
        dtype=np.int64
    )

    occupation[
        np.asarray(numbers) - 1
    ] = 1

    direct_mass = configuration_log_mass(
        factors,
        occupation
    )

    require(
        np.isclose(
            map_log_mass,
            direct_mass,
            atol=1.0e-10
        ),
        "Zavrsna MAP masa nije konzistentna."
    )

    map_log_probability = (
        map_log_mass - log_partition
    )

    require(
        map_log_probability <= 1.0e-10,
        "Neispravna zavrsna MAP verovatnoca."
    )

    return Result(
        path=path,
        validation_nll=validation_nll,
        test_nll=float(test_nll),
        numbers=numbers,
        parameters=parameters,
        factors=factors.copy(),
        log_partition=log_partition,
        map_log_probability=map_log_probability,
        history_size=size
    )


# ================================================================
# OUTPUT
# ================================================================

def print_header():

    print(SEPARATOR)
    print("Quantum Gauge Cartan Torsion V1")
    print("U(1) Connection | Wilson Holonomy | Cartan Torsion")
    print("Qiskit 9 Qubits | Quantum Conditional Memory")
    print("Exact Cyclic Transfer Distribution | Global MAP")
    print(SEPARATOR)


def print_result(result):

    print()
    print(result.path.name)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.numbers)}"
    )

    if DETAILS:

        print(
            f"ISTORIJA   | {result.history_size}"
        )

        print(
            f"FAZA       | {result.parameters.phase_gain:.6f}"
        )

        print(
            f"TORZIJA    | {result.parameters.torsion_gain:.6f}"
        )

        print(
            f"MERENJE    | {result.parameters.measurement:.6f}"
        )

        print(
            f"MESANJE    | {result.parameters.mixing:.6f}"
        )

        print(
            f"LOG Z      | {result.log_partition:.12f}"
        )

        print(
            f"LOG P MAP  | {result.map_log_probability:.12f}"
        )


# ================================================================
# IDENTICAL NEXT DIAGNOSTICS
# ================================================================

def compare_identical_results(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.numbers != second.numbers:
            continue

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.path.name)
        print(second.path.name)

        difference = float(
            np.max(
                np.abs(
                    first.factors
                    - second.factors
                )
            )
        )

        if difference < 1.0e-12:

            print(
                "UPOZORENJE: lokalni kvantni faktori su isti."
            )

        else:

            print(
                "Razliciti kvantni faktori daju isti MAP."
            )

        if DETAILS:

            print(
                f"MAKSIMALNA RAZLIKA | {difference:.12e}"
            )


# ================================================================
# MAIN
# ================================================================

def main():

    print_header()

    if RUN_INTERNAL_CHECKS:

        run_internal_checks()

        if DETAILS:
            print("INTERNE PROVERE | OK")

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    require(
        len(results) == len(FILES),
        "Nisu obradjena sva tri CSV fajla."
    )

    compare_identical_results(
        results
    )

    print()
    print(SEPARATOR)


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Gauge Cartan Torsion V1
U(1) Connection | Wilson Holonomy | Cartan Torsion
Qiskit 9 Qubits | Quantum Conditional Memory
Exact Cyclic Transfer Distribution | Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54505628
TEST       | NLL 16.54840549
NEXT       | 11 13 14 15 31 32 35

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54948602
TEST       | NLL 16.54693721
NEXT       | 09 15 18 19 21 27 29

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54530068
TEST       | NLL 16.55009004
NEXT       | 03 05 06 13 26 34 37

==================================================================
"""



"""
Quantum Gauge Theory - Cartan Torsion. 

Koristim tri ideje:
- Gauge Theory — lokalne kvantne transformacije za svih 39 brojeva.
- Paralelni transport i holonomija — akumulacija faza kroz istorijska kola.
- Cartanova torzija — modelovanje razlike između redosleda istorijskih prelaza.
Qiskit direktno određuje prediktivne amplitude za NEXT. 


Model koristi dve geometrijske veličine za svaku petlju između dva kola. 
Ugao povratka meri holonomiju, a pomeraj koji ostaje posle obilaska daje diskretnu analogiju torzije. 
Obe ulaze u faze Qiskit kola.


Kvantno prediktivno jezgro bez klasičnog ML-a. 
Koristim lokalne U(1) transformacije, holonomiju i diskretnu analogiju Cartanove torzije. 
Qiskit amplitude neposredno određuju zajedničku raspodelu kombinacija.

Klasični deo obavlja hronološku validaciju, egzaktnu normalizaciju i pronalaženje globalnog MAP maksimuma. 
"""
