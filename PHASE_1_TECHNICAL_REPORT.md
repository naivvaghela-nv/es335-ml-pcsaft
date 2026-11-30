# From Molecular Structure to Phase Equilibrium

## Phase I: ML-Assisted PC-SAFT for Pure-Component VLE of Hydrocarbons

**Technical monograph, experiment history, implementation guide, and foundation for Phase II**  
**ES335 Machine Learning | Indian Institute of Technology Gandhinagar**  
**Project:** ML-Assisted PC-SAFT for Pure-Component VLE of Hydrocarbons  
**Phase I record:** October–November 2026  
**Document revision:** 30 November 2026

[Source repository](https://github.com/naivvaghela-nv/es335-ml-pcsaft) · [Interactive research website](https://naivvaghela-nv.github.io/es335-ml-pcsaft/) · [Repository README](README.md) · [Reproducibility guide](REPRODUCIBILITY.md)

> **Purpose.** This document explains not only the final model but the entire reasoning behind the first phase: how the problem originated, why the chemical scope was restricted, how the data and representations were constructed, how models were compared, why the simplest shortlisted configuration was selected, how thermodynamics was integrated, how the results were verified, and what a successor should investigate next. It is intended to be read before modifying the project, defending its methodology, or interpreting its results.
>
> **Evidence boundary.** This is a retrospective account based on the original project-planning notes, dated development findings, recorded terminal output, archived Python implementations, website packages, and the public repository README accessible on 30 November 2026. Exact code details are given where the archived source supports them. The full latest Git tree, original initial-curation implementation, all numerical CSV files, dependency locks, and complete commit history could not be retrieved during preparation. The repository's actual committed files remain the authoritative source for those details. Proposed extensions and explanatory examples are explicitly distinguished from experiments that were completed. The scientific evaluation has been reproduced in the original Windows environment; this is not a certification of every operating system or a complete raw-data-to-results rebuild.

---

## Executive summary

A conventional PC-SAFT calculation requires molecule-specific fitted parameters. The central idea of this project was to estimate those parameters from chemical structure using supervised learning and then let an existing molecular equation of state perform the physical property calculations. Instead of directly learning vapor pressure as a black-box function of temperature and molecule, the model learns a temperature-independent parameter triplet that can be passed to a thermodynamic solver.

The Phase I population comprises **194 saturated, neutral, nonassociating hydrocarbons with 3–20 carbon atoms**, selected from the published Esper2023 parameter collection distributed by FeOs. The input is a numerical representation of a molecule's structure; the supervised targets are the PC-SAFT segment number $m$, segment diameter $\sigma$, and reduced dispersion energy $\epsilon/k_B$. A fixed molecule-wise split allocated 155 structures to training and development and 39 to the final holdout. The training pool was used for parameter-prediction cross-validation, descriptor comparisons, and a separate downstream vapor–liquid equilibrium (VLE) development evaluation.

Feature representations grew from five interpretable descriptors to twelve, twenty-eight, and finally 156 features, including a chirality-aware 128-bit Morgan fingerprint. Extra Trees with 156 features improved parameter-prediction MAE relative to its 28-feature version. Nevertheless, when the candidate parameters were propagated through FeOs, the five-feature Ridge model produced the lowest saturation-pressure error among the three shortlisted configurations. This distinction between accurate intermediate predictions and accurate end-use physical predictions became the central scientific finding.

| Phase I outcome | Recorded value |
|---|---:|
| Raw Esper2023 collection | 1,842 records |
| Curated Phase I population | 194 molecules |
| Training/development pool | 155 molecules |
| Frozen final holdout | 39 molecules |
| Chosen parameter model | Three separate Ridge regressors, each with $\alpha=1$ |
| Final input representation | Five original molecular descriptors |
| Full development pressure MAPE, Ridge-5 | 16.2203% |
| Full development pressure MAPE, Ridge-12 | 17.9553% |
| Full development pressure MAPE, Extra-Trees-156 | 25.9094% |
| Final holdout pressure MAPE | **20.544767%** |
| Final holdout saturated-liquid-density MAPE | **2.663745%** |
| Comparable final pressure and density states | **156/156 each** |
| Independent isolated rerun in the original environment | Both reported MAPEs reproduced with 0.000000 percentage-point difference at displayed precision |

The two final property errors measure agreement with **PC-SAFT calculations using published fitted parameters**, not agreement with independent laboratory measurements. The 156 state points are four temperatures for each of 39 molecules, not 156 independent chemical samples. The temperature grid is defined by reference-PC-SAFT critical temperatures. Numerical convergence is not predictive accuracy. These qualifications are part of the result, not optional caveats.

Phase I establishes a transparent, reproducible baseline and an important methodological lesson. It does not establish that Ridge-5 is universally optimal, that the method is ready for arbitrary molecules, or that it outperforms experimental fitting. Phase II should improve representation, physical objectives, uncertainty analysis, chemical coverage, and independent validation while preserving the frozen Phase I evidence.

## Contents

1. [Project origins and evolution](#1-project-origins-and-evolution)
2. [Thermodynamic foundations](#2-thermodynamic-foundations)
3. [Data source, scope, and curation](#3-data-source-scope-and-curation)
4. [Molecular representations and feature engineering](#4-molecular-representations-and-feature-engineering)
5. [Experimental design and leakage prevention](#5-experimental-design-and-leakage-prevention)
6. [Learning algorithms and preprocessing](#6-learning-algorithms-and-preprocessing)
7. [Parameter-prediction experiments](#7-parameter-prediction-experiments)
8. [FeOs integration and downstream evaluation](#8-feos-integration-and-downstream-evaluation)
9. [Sensitivity analysis and the central scientific finding](#9-sensitivity-analysis-and-the-central-scientific-finding)
10. [Final frozen evaluation and results](#10-final-frozen-evaluation-and-results)
11. [Software, implementation, and repository architecture](#11-software-implementation-and-repository-architecture)
12. [Reproducing and auditing Phase I](#12-reproducing-and-auditing-phase-i)
13. [Interactive website and development history](#13-interactive-website-and-development-history)
14. [Limitations, claims, and research integrity](#14-limitations-claims-and-research-integrity)
15. [Phase II research roadmap](#15-phase-ii-research-roadmap)
16. [Technical defense and questions](#16-technical-defense-and-questions)
17. [Glossary](#17-glossary)
18. [References and evidence register](#18-references-and-evidence-register)

---

## 1. Project origins and evolution

### 1.1 How the project began

The project originated from a discussion about connecting chemical engineering and machine learning in the ES335 course. A chemical engineering professor suggested focusing on molecular equations of state such as PC-SAFT and learning their parameters from molecular information using existing data, rather than treating a large empirical multiparameter equation of state as the primary learning target. This suggestion established the core direction: **learn molecular parameters, preserve the physical equation of state, and examine how the learned parameters affect thermodynamic properties.**

The idea was initially broader than the completed study. Early planning considered parameter regression, direct vapor-pressure prediction, association-parameter prediction for hydrogen-bonding compounds, and graph neural networks. Candidate data sources discussed included ThermoML, NIST and commercial thermodynamic databases. Initial model ideas included ordinary linear regression, tree ensembles, gradient boosting and neural networks. The course proposal-stage record listed Python, numerical and chemistry libraries, FeOs, plotting, version control, and a browser-based deliverable. These were alternatives and proposed tools; not all were implemented or used to generate the final results.

The project was registered as an individual ES335 undergraduate working-website project in October 2026. The scope was narrowed to pure-component hydrocarbons. That decision made it possible to complete a scientifically controlled experiment with three common PC-SAFT parameters before attempting polar molecules, associating substances, binary interactions, or learned end-to-end thermodynamic objectives.

### 1.2 The research question

The question eventually became:

> Can molecular descriptors predict the three pure-component PC-SAFT parameters of saturated nonassociating hydrocarbons, and how accurately do the predicted parameters reproduce reference PC-SAFT saturation pressure and saturated-liquid density for unseen molecular structures?

There are two linked but different subproblems:

1. **Parameter regression:** Given a molecule's structure, estimate $m$, $\sigma$ and $\epsilon/k_B$.
2. **Property evaluation:** Given these estimates and a specified temperature, solve the PC-SAFT phase-equilibrium problem and compare the computed properties to the published-parameter reference.

The first subproblem asks whether an ML model can recover fitted labels. The second asks whether those labels are good enough for their intended physical use. It is possible to perform well at one and poorly at the other. Recognizing this became essential to selecting the final model.

### 1.3 Why learn parameters instead of directly learning properties?

A direct property regressor could take molecular structure and temperature and output a vapor pressure or density. Such a model is a reasonable alternative, but it has to learn the temperature dependence and the chemical dependence together, and property predictions are not automatically tied to a consistent equation of state.

The chosen hybrid approach takes advantage of an established physical solver:

```mermaid
flowchart LR
    A[SMILES molecular structure] --> B[RDKit descriptors]
    B --> C[Supervised parameter regressors]
    C --> D[Predicted m, sigma, epsilon/k]
    D --> E[FeOs PC-SAFT EOS]
    T[Specified temperature] --> E
    E --> F[Saturation pressure]
    E --> G[Saturated-liquid density]
```

A parameter triplet can be reused at multiple temperatures. The solver enforces the equilibrium equations of the chosen EOS rather than making independent unconstrained pressure and density predictions. This does not guarantee physically accurate parameters, valid phase equilibria, or experimental agreement. It does provide a structured way to reuse thermodynamic knowledge and separate ML error from EOS behavior.

The project is best described as **ML-assisted molecular thermodynamics** or a sequential physics-guided pipeline. Phase I did not backpropagate a thermodynamic residual through FeOs, impose a physics-informed neural-network loss, or train a differentiable PC-SAFT model. Those are possible Phase II developments, not accomplishments of the present phase.

### 1.4 Milestones: what happened in what order

The sequence below reconstructs the development history at the resolution supported by the planning record, saved scripts and terminal evidence. It is not a claim about the exact date of every commit.

| Milestone | Work performed | Why it mattered |
|---|---|---|
| Problem selection, October 2026 | Explored molecular EOS learning ideas and chose pure-component hydrocarbon PC-SAFT | Converted a broad research interest into a tractable supervised-learning problem |
| Data acquisition and initial curation | Selected the Esper2023 parameter collection and a fixed 194-molecule hydrocarbon subset | Established chemically compatible targets and a consistent experimental population |
| First representation and baselines | Built five structure-derived descriptors; compared simple and ensemble regression approaches; froze the original molecule-wise split | Created an interpretable reference point before adding complexity |
| Initial thermodynamic integration | Fitted Ridge-5 on a development subset and used FeOs for 12 validation molecules | Proved that predicted parameters could be consumed by a working EOS solver |
| Representation investigation | Counted identical descriptor vectors, then added seven descriptors, sixteen more descriptors, and 128 Morgan bits | Tested whether molecular identity and topology were being lost by the representation |
| Training-only model comparison | Compared Ridge, Random Forest and Extra Trees across richer representations with three-fold CV | Identified the strongest parameter-prediction configurations without selecting on final holdout errors |
| Dataset-expansion audit | Inspected additional Esper2023 candidates without adding them to the original population | Separated a future chemistry expansion from the existing experiment |
| Downstream comparison | Compared Ridge-5, Ridge-12 and Extra-Trees-156 first on 12 and then all 39 development-validation molecules | Discovered that stronger parameter MAE did not guarantee stronger VLE performance |
| Additional scientific evaluation | Added saturated-liquid-density evaluation and local pressure sensitivity/error decomposition | Investigated the physical consequences of joint parameter deviations |
| Final model freeze and holdout | Selected Ridge-5, refitted on 155 molecules, evaluated 39 previously reserved molecules | Established an honest final assessment |
| Presentation and reproducibility | Built a static interactive website, updated documentation and disclosure, checked file hashes, reproduced the frozen evaluation in isolation | Made the completed scientific results interpretable and auditable |
| Phase II planning | Retained Phase I as the historical benchmark rather than tuning the old final test | Prepared for further improvements without erasing the original evidence |

Dated development notes from 2 November still described the final holdout as pending. They are historical records of an intermediate stage; the final evaluation and isolated recomputation reported in the November submission period supersede that status. Do not treat an early note saying “pending” as the current scientific result.

---

## 2. Thermodynamic foundations

### 2.1 What is an equation of state?

An equation of state (EOS) relates thermodynamic state variables. The ideal gas law is the simplest familiar example:

$$
PV=nRT.
$$

It ignores most intermolecular interactions and is inadequate for describing the liquid phase and many high-density conditions. Real-fluid equations of state incorporate molecular size, interactions, and nonideal behavior. An EOS can be used to calculate not just pressure but phase equilibrium and related properties when supplied with the appropriate parameters and thermodynamic variables.

PC-SAFT stands for **Perturbed-Chain Statistical Associating Fluid Theory**. Gross and Sadowski introduced the PC-SAFT formulation in 2001 [1]. Its appeal for this project is the connection between the pure-component parameters and an effective molecular picture: molecules are represented as chains of interacting segments rather than merely as unrelated fitted coefficients in a property correlation.

### 2.2 The three parameters

For the nonassociating, nonpolar version relevant to this restricted study, the parameter triplet is:

| Symbol | Code column | Unit | Physical interpretation |
|---|---|---|---|
| $m$ | `m` | Dimensionless | Effective segment number, governing chain size and connectivity in the model |
| $\sigma$ | `sigma` | Å (angstrom) | Effective segment diameter, associated with excluded volume and packing |
| $\epsilon/k_B$ | `epsilon_k` | K | Effective dispersion-energy scale divided by the Boltzmann constant, associated with attractions |

An angstrom is $10^{-10}$ m. The `epsilon_k` column is already the energy divided by $k_B$ and is expressed as a temperature; it is not a raw energy in joules. A fitted $m$ need not be an integer and is not the same as the number of carbon atoms. Likewise, $\sigma$ is not a directly measured molecular diameter or the exact diameter of a carbon atom. These are effective parameters jointly fitted within a specific EOS formulation and data protocol.

Qualitatively, changing chain length and segment diameter modifies the packing and repulsive contributions; changing the energy parameter modifies the attractive contribution. All three can influence saturation pressure, liquid density and the critical point together. There is no generally valid one-to-one mapping of one parameter to one measured property.

### 2.3 Why a Helmholtz-energy model is useful

A statistical-mechanical EOS is conveniently expressed using the Helmholtz free energy. Let $a^r=A^r/(nRT)$ be the dimensionless residual molar Helmholtz energy, and let $\rho_{\mathrm{mol}}=n/V$ denote molar density. Schematically, for a nonassociating PC-SAFT system,

$$
a^r=a^{\mathrm{hard\ chain}}+a^{\mathrm{dispersion}}.
$$

More general SAFT/PCP-SAFT variants may include additional association or polar terms. The molecular parameters enter these residual-energy expressions. Pressure can be obtained from the volume derivative of the Helmholtz energy; equivalently, in terms of molar density,

$$
P=\rho_{\mathrm{mol}}RT\left[1+\rho_{\mathrm{mol}}\left(\frac{\partial a^r}{\partial\rho_{\mathrm{mol}}}\right)_T\right].
$$

This expression explains why changing a parameter affects a nonlinear physical computation rather than simply adding a fixed amount to pressure. FeOs handles the complete EOS implementation and the derivatives required by the equilibrium solver. The equation above is background explaining the architecture, not a claim that the project hand-coded the PC-SAFT residual-energy expression.

### 2.4 Pure-component vapor–liquid equilibrium

At equilibrium a pure fluid may coexist in a liquid phase and a vapor phase. Both phases must share the same temperature, pressure and chemical potential:

$$
T^L=T^V,\qquad P^L=P^V,\qquad \mu^L=\mu^V.
$$

The chemical-potential condition is also expressible as equality of fugacity for the same chemical component. A phase-equilibrium solver determines the liquid and vapor states satisfying these conditions at the requested temperature. The saturation pressure is the common pressure of the two phases. The saturated-liquid density is the mass density of the liquid solution at coexistence.

Density in the output tables is **mass density** in kg/m³, not molar density in mol/m³. The molecular molar mass connects the two by $\rho_{\mathrm{mass}}=M\rho_{\mathrm{mol}}$ when $M$ is expressed in kg/mol. The original published record is retained when constructing the predicted EOS, including its molar-mass metadata; only the three learned parameters are replaced.

### 2.5 Critical temperature and the evaluation grid

As a pure fluid approaches its critical point, the liquid and vapor phases become indistinguishable. Above the critical temperature there is no ordinary liquid–vapor coexistence curve of that pure component. Therefore, an arbitrary fixed absolute temperature is not equally suitable for every molecule: propane and a large hydrocarbon have quite different temperature ranges.

The experiment used four reduced-temperature fractions of each molecule's **reference-PC-SAFT** critical temperature:

$$
T\in\{0.65T_{c,\mathrm{ref}},\ 0.70T_{c,\mathrm{ref}},\ 0.75T_{c,\mathrm{ref}},\ 0.80T_{c,\mathrm{ref}}\}.
$$

The same absolute temperatures were supplied to the reference and predicted EOS. That makes the pressure and density comparison meaningful at matching physical conditions. A grid based on each model's own critical temperature would compare different absolute temperatures and confound parameter error with grid definition.

However, a reference-derived temperature grid uses information that a genuinely novel molecule might not provide. It is appropriate for a controlled benchmark, but it qualifies any claim that the entire demonstration operates from SMILES alone. Phase II should include evaluation at independently supplied absolute temperatures and a procedure for checking whether the predicted EOS supports coexistence at those temperatures.

### 2.6 Why the source parameters are not experimental observations

The Esper2023 labels were fitted by the authors of the source parametrization using experimental thermodynamic data [2]. The present project takes those fitted labels as regression targets. The project does not obtain a new set of laboratory measurements merely by feeding the labels back into PC-SAFT. Its reference pressures and densities are computed quantities.

There are consequently three distinct layers of possible error:

- Error between ML parameters and published fitted parameters.
- Error between ML-assisted PC-SAFT properties and properties computed with the published parameters (the Phase I downstream benchmark).
- Error between either EOS prediction and actual experimental measurements (not independently benchmarked in Phase I).

The last layer cannot be deduced from the second without actual experimental data. Even perfectly reproducing the published parameter triplet would reproduce that reference model's behavior, not guarantee exact physical truth.

---

## 3. Data source, scope, and curation

### 3.1 Choice of the source dataset

The raw source was the FeOs-distributed `parameters/pcsaft/esper2023.json` file. Its underlying publication is Esper, Bauer and Rehner, *PCP-SAFT Parameters of Pure Substances Using Large Experimental Databases* (2023) [2]. The collection covers 1,842 substances and supplies fitted pure-component parameters associated with chemical identifiers. It includes nonassociating, associating and polar substances, which do not all share the same minimal parameter schema.

This choice was practical and scientifically appropriate for Phase I:

- The targets needed by the learning task already existed in a consistent machine-readable source.
- A published parametrization can be cited and traced back to the research that produced it.
- FeOs distributes the records in a format that its own software can consume, simplifying consistent reference EOS construction.
- Chemical identifiers such as SMILES support deterministic structure-based feature extraction.
- A common source reduces confounding between labels fitted using unrelated EOS conventions.

The source is not a random sample of all hydrocarbons. Its composition depends on available measurements, prior chemical research, and the source authors' selection and fitting procedure. The original source paper and associated data should be credited; public availability alone is not a substitute for checking redistribution permissions.

### 3.2 Why we restricted the dataset

The raw collection contains substances whose thermodynamic treatment may require extra polar or association parameters. Mixing those into a model that predicts only $m$, $\sigma$ and $\epsilon/k_B$ would make the learning target inconsistent: even a perfect prediction of the three parameters would leave out terms that are necessary for the reference model of some molecules.

The Phase I dataset therefore restricts the intended chemical domain to:

| Scope condition | Reason |
|---|---|
| Pure components | Avoid mixture composition, combining rules, and binary interaction parameters |
| Carbon and hydrogen only | Avoid heteroatom chemistry and many additional interaction mechanisms |
| Saturated structures | Restrict bond-type and electronic-structure diversity; include suitable cyclic and branched saturated hydrocarbons |
| Neutral, closed-shell, single connected molecules | Exclude ions, radicals, disconnected mixtures and unsupported chemical records |
| 3–20 carbon atoms | Limit extrapolation in molecule size; avoid very small exceptional species and larger molecules beyond the initial range |
| Nonassociating records without extra polar EOS terms | Ensure the three chosen parameters describe the intended EOS representation |
| Finite, positive fitted targets and parseable structural identifiers | Prevent obviously invalid supervised targets and unsupported EOS inputs |
| Unique canonical molecular identities | Avoid duplicate structures being treated as independent training/test observations |

These constraints do not imply that saturated hydrocarbons are physically identical. Straight-chain, branched, monocyclic and more complicated cyclic hydrocarbons can have different shapes and intermolecular behavior. The restricted population still contains meaningful structural diversity and is large enough to test the basic method.

### 3.3 Data schema and the unit of observation

One row of `data/processed/hydrocarbons_initial.csv` corresponds to one curated molecular structure, not one temperature state. The frozen evaluator and feature-expansion scripts establish the following central schema.

| Field(s) | Role | Used as final model input? |
|---|---|---|
| `name`, `cas` | Human-readable name and CAS identifier used for traceability | No |
| `smiles` | Canonical molecular identity and structural input to RDKit; join/split key | Indirectly, through descriptors |
| `m`, `sigma`, `epsilon_k` | Published fitted PC-SAFT target columns | No; training labels only |
| `molecular_weight` | Molecular mass descriptor | Yes |
| `carbon_count` | Number of carbon atoms | Yes |
| `ring_count` | Ring-count descriptor | Yes |
| `rotatable_bonds` | Rotatable-bond descriptor | Yes |
| `branch_points` | Branching descriptor | Yes |
| Additional descriptor and fingerprint columns | Richer structural representations in generated feature tables | Only in development alternatives |
| `split` | `train`/`test` assignment in the separate split CSV | No |

Name, CAS and molecular targets must not be encoded as predictors. Names can contain information about structure, but using them directly as categorical identifiers risks memorizing labels; the model instead works on chemically motivated descriptors. Published parameter values are excluded from the feature computation. The temperature and reference critical temperature are also not inputs to the three Phase I regressors.

### 3.4 How to curate a chemically consistent table

The original 194-row table is preserved as the frozen scientific input. The full first-generation extraction script was not available for this retrospective. The archived `audit_expansion_candidates.py`, the reference-matching implementations, and the public README establish the scope and detailed later filtering logic. The following algorithm expresses that documented curation policy. It is **not** an assertion that it reproduces the original CSV byte-for-byte, nor should it replace the frozen table without an exact hash check.

```text
Read the published JSON records.
For each record:
    Exclude records with additional EOS terms (mu, q, association_sites).
    Obtain the structural identifier (SMILES); reject missing/unparseable values.
    Parse while preserving explicit hydrogen atoms for chemical checks.
    Reject isolated hydrogen and disconnected molecular fragments.
    Require at least one carbon atom and no elements besides C and H.
    Reject charged species and radicals.
    Require finite, positive m, sigma, and epsilon_k labels.
    Remove ordinary explicit hydrogens and canonicalize the structure.
    Require only single bonds for the saturated Phase I subset.
    Require 3 <= carbon count <= 20.
    Deduplicate canonical structures; inspect conflicting fitted records.
    Compute the original structure-only molecular descriptors.
    Retain the identity, original published labels and descriptors.
Freeze the resulting dataset and preserve the original molecule-wise assignments.
```

A saturated hydrocarbon has no carbon–carbon double, triple, or aromatic bonds. Rings with single bonds may still be saturated. In the expansion-audit implementation, saturation was tested by requiring all bonds in the normalized RDKit graph to be `Chem.BondType.SINGLE`. The exact handling of unusual stereochemistry, duplicate conflicting labels, and the original ordering of the first curation implementation should be verified against the original repository code, rather than inferred from this later audit.

#### Why canonical SMILES?

SMILES is a text representation of a molecular graph [4]. Multiple strings can represent the same structure, so comparing arbitrary SMILES strings without normalization is unreliable. RDKit's canonical SMILES generation gives a consistent identifier within a given implementation and configuration. The later matching and audit code explicitly used `canonical=True, isomericSmiles=True` to retain encoded stereochemical information where present.

Canonicalization is not the same as eliminating all isomers. Distinct isomers should remain distinct molecules; they may have different fitted parameters. Canonicalization also does not resolve every ambiguity in source data, salts, tautomers or duplicate parametrizations. The relevant scope was intentionally restricted, and the code separately checked charge, fragments and chemical composition.

### 3.5 The explicit-hydrogen issue and its resolution

During FeOs reference-record scanning, RDKit encountered isolated hydrogen and other records that were inappropriate for the hydrocarbon study. The original integration script directly called `Chem.MolFromSmiles(smiles)`; the default hydrogen handling could generate warnings when isolated explicit hydrogen was encountered.

The revised record scan introduced the following approach:

```python
parser = Chem.SmilesParserParams()
parser.removeHs = False
mol_with_h = Chem.MolFromSmiles(smiles, parser)
```

It then checked the graph before calling `Chem.RemoveHs`, rejected isolated `[H]`, required a single fragment, and required carbon/hydrogen composition. Only valid records were normalized for lookup. The update also counted exclusions such as invalid SMILES, isolated hydrogen, disconnected structures and non-hydrocarbons. These diagnostics are preferable to hiding warnings globally.

This change concerns matching the published FeOs records to curated structures, not retraining the model or changing the 194-row frozen data. The final evaluator already contains hydrogen-safe matching. A separate local diff in `src/integrate_ridge_feos.py` showed the same kind of fix during the submission period; its latest commit status is not established by the archived diff alone. A successful run of the final evaluator does not prove that the separate historical pilot script was rerun.

### 3.6 Dataset-expansion audit: why we did not simply use more data

The original development investigation asked whether the dataset could be enlarged without leaving the chemical domain. The read-only audit scanned the raw Esper2023 records and compared candidate canonical identities against the frozen 194 molecules. It reported the following **233 new unique candidates**:

| Candidate group | Count |
|---|---:|
| Saturated C21+ hydrocarbons | 21 |
| Unsaturated/aromatic C3–C20 hydrocarbons | 210 |
| Unsaturated/aromatic C21+ hydrocarbons | 2 |
| Additional saturated C3–C20 candidates reported | 0 |
| Total new candidates | **233** |

The same recorded audit reported 1,235 records flagged for additional EOS terms, 194 existing Phase I structures, 158 non-C/H records, 16 multiple-fragment records, five structures with fewer than three carbons and one isolated-hydrogen case. These categories follow the script's sequential rejection logic and should not be treated as independent counts of all chemical properties across the raw collection. For example, a record rejected for additional EOS terms was not necessarily tested by all later conditions.

This audit was useful because it demonstrated that obtaining a substantially larger dataset meant changing the scientific question. Including C21+ molecules introduces a larger size regime; including unsaturated and aromatic molecules introduces different bonding and electronic behavior. Combining all candidates with the old 194 and redoing the split after seeing the original test results would invalidate the intended comparison.

Phase I therefore retained the original dataset. The candidate list was saved as a planning artifact for later chemistry and parameter-schema review; the 233 candidates are not a validated Phase II training set.

---

## 4. Molecular representations and feature engineering

### 4.1 From SMILES to numerical features

A conventional scikit-learn regressor requires a fixed-length numerical feature vector. The molecular graph has a variable number of atoms and bonds. Feature engineering bridges these representations.

RDKit parses the SMILES string into atoms, bonds, ring information and related graph properties. A descriptor is a numerical summary of the molecular structure. Examples are molecular mass, the number of rings, and a topological complexity index. A fingerprint is a representation that encodes the presence or counts of structural patterns, often using a fixed-length binary vector. Neither descriptor labels nor fingerprints in Phase I require fitted PC-SAFT parameters to be computed.

The project explored progressively richer representations on the **same molecular population**, preserving the original target values and split. This allowed differences in parameter performance to be associated with representations and algorithms rather than with a simultaneous change in the dataset.

### 4.2 Original five descriptors

The final model uses these five columns, in this exact order:

```python
FEATURES = [
    "molecular_weight", "carbon_count", "ring_count",
    "rotatable_bonds", "branch_points",
]
```

| Descriptor | Information represented | Why it could help predict PC-SAFT parameters |
|---|---|---|
| Molecular weight | Molecular mass, typically expressed in g/mol | Proxy for molecular size and series trends |
| Carbon count | Size of the carbon skeleton | Related to effective chain length and intermolecular contact scale |
| Ring count | Cyclic topology | Distinguishes cyclic structures from acyclic chains and relates to shape constraints |
| Rotatable bonds | Conformational flexibility; the specific counting convention is set by the descriptor implementation | Distinguishes flexible chains from constrained structures |
| Branch points | Extent of branching in the carbon skeleton | Provides structural information beyond carbon count and mass |

The exact first-generation routines used to calculate these five values, particularly the branching convention, should be checked in the original curation/feature-generation code. A common branching proxy is the count of carbon atoms with at least three carbon neighbors; this is an explanatory example, not proof that the first-generation script used that precise definition. The frozen five columns in `hydrocarbons_initial.csv` are the authoritative inputs for reproducing Phase I.

Molecular weight and carbon count are correlated in this restricted domain. This is one reason regularized regression is a sensible starting point; the descriptors are not independent physical axes, and none alone determines a PC-SAFT parameter.

### 4.3 The collision problem

The first representation was deliberately simple. Its weakness is that chemically distinct structures can have identical numerical summaries. When two molecules have identical features $x_a=x_b$, any deterministic regressor $f$ produces the same prediction for both, $f(x_a)=f(x_b)$, even when their true target values differ.

For a simple illustration, suppose two different structures have identical descriptors but segment-number targets 2 and 3. A deterministic squared-error regressor cannot predict both correctly from those features alone. The best common prediction for that pair under squared loss is 2.5. This error is a limitation of the representation, not something that a more complicated algorithm can fix while retaining identical inputs.

The project measured collisions using exact equality of the selected feature columns on the 155 training-pool molecules. `duplicated(subset=columns, keep=False)` counts every row participating in a collision group, including the first member. `drop_duplicates(subset=columns)` counts distinct feature vectors. A feature-vector collision is not the same as a duplicate molecule: the former concerns the representation, the latter concerns chemical identity.

### 4.4 Twelve descriptors: adding topological information

Seven descriptors were added to the original five:

| RDKit column | Main information captured |
|---|---|
| `BertzCT` | Graph complexity |
| `Chi0v` | Valence-weighted zero-order connectivity |
| `Chi1v` | Valence-weighted first-order connectivity |
| `Chi2v` | Valence-weighted second-order connectivity |
| `Kappa1` | First-order molecular shape index |
| `Kappa2` | Second-order molecular shape index |
| `BalabanJ` | Distance/connectivity-based graph index |

The connectivity and shape indices distinguish structures having similar gross molecular size but different arrangement of atoms and bonds. They are mathematical graph descriptors, not fitted thermodynamic parameters. The initial enhanced feature-building step produced `data/processed/hydrocarbons_enhanced.csv`; later archived code requires that file as the basis of the richer table. Preserve the original descriptor routines and RDKit version when rebuilding it.

### 4.5 Twenty-eight descriptors: a richer molecular graph summary

The archived `build_richer_features.py` added sixteen values to the twelve-feature representation:

| Group | Exact columns | Motivation |
|---|---|---|
| Higher-order connectivity and shape | `Chi3v`, `Chi4v`, `Kappa3` | Distinguish longer graph paths and additional topology |
| Computed physicochemical summaries | `MolLogP`, `MolMR`, `LabuteASA` | Provide estimated partitioning, molar refractivity and accessible-surface summaries from structure |
| Ring and stereochemical descriptors | `NumBridgeheadAtoms`, `NumSpiroAtoms`, `NumAliphaticRings`, `NumAtomStereoCenters` | Describe constrained, fused/spiro and stereochemically complex structures |
| Carbon substitution counts | `primary_carbons`, `secondary_carbons`, `tertiary_carbons`, `quaternary_carbons` | Distinguish carbon atoms with one through four carbon neighbors |
| Ring-size counts | `five_member_rings`, `six_member_rings` | Distinguish important cyclic structural patterns |

The four substitution counts were explicitly calculated from the number of carbon neighbors of each carbon atom. Ring-size counts were obtained using the ring list from `Chem.GetSymmSSSR`. The `MolLogP` and `MolMR` values are RDKit-computed descriptors, not measured property labels supplied from the reference dataset. They can be derived at prediction time from structure, which is why they are legitimate candidate inputs.

The build script checked unique SMILES, exact molecule-set agreement with the frozen split, presence of the twelve base columns, finite numeric feature values and the expected 194-row dataset. It appended the new descriptors without changing the published targets or split. It created `data/processed/hydrocarbons_richer.csv`.

### 4.6 156 features: Morgan fingerprints

A fixed-length Morgan fingerprint was added to the 28 numerical descriptors. Morgan fingerprints describe neighborhoods around atoms by iteratively expanding the local graph environment and mapping the resulting identifiers into a fixed-length representation. The archived generator configuration was:

```python
FP_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=128,
    includeChirality=True,
)
```

The generator returned a binary fingerprint, converted to a NumPy array and stored as columns `morgan_000` through `morgan_127`. The 128 bits plus 28 descriptors give **156 features**. Radius 2 includes environments extending to two bond steps from a central atom. Chirality-aware encoding helps distinguish certain stereochemical environments when that information is encoded in the input structure.

A fingerprint is not a unique molecule identifier. Different graph environments can map to the same bit in a folded fingerprint. A presence/absence bit also loses count information unless a count representation is used. Thus a larger fingerprint length or count fingerprint might reduce some information loss, but would require another controlled experiment. The 128-bit choice was the concrete Phase I configuration, not a demonstrated optimum.

### 4.7 Recorded collision results

| Feature representation | Number of training molecules belonging to collision groups | Distinct vectors out of 155 |
|---|---:|---:|
| Original 5 | 77 | 106 |
| Enhanced 12 | 11 | 149 |
| Richer 28 | 11 | 149 |
| Richer 28 + Morgan128 = 156 | 3 | 153 |

The twelve-feature representation removed a large fraction of the collisions visible with the original five. The additional sixteen descriptors did not further improve the exact collision count in this pool. Adding the Morgan bits improved discrimination further. These are concrete representation-level observations.

Notice that 77 collision-group members is not the same as $155-106=49$ repeated excess rows. The former counts all members in groups of at least two, while the latter counts extra rows beyond one representative per distinct vector. Neither count says how different the target values are within those groups. A finer Phase II analysis should inspect the label variance within collision groups and the effect on prediction error.

### 4.8 Why PCA was not used in the final model

Principal component analysis (PCA) creates a new set of linear combinations of the original features by identifying directions of high variance. After centering (and, when appropriate, scaling) a feature matrix $X$, eigenvectors of the covariance matrix define these directions. Projecting onto the first $q$ components gives a $q$-dimensional representation. PCA is unsupervised: the directions are selected from the feature covariance, not from the target or downstream VLE error.

The selected Phase I model did **not** use PCA. Its five inputs are five original molecular descriptors, not five principal components derived from 156 features. The observed model selection compared predefined feature representations and algorithms. It was not an exhaustive combinatorial feature-selection search.

PCA might help reduce redundancy for a high-dimensional linear model, but the most variable directions in a molecular representation need not be the most useful for predicting $m$, $\sigma$, $\epsilon/k_B$, or saturation pressure. PCA also reduces the immediate interpretability of the original columns. If evaluated in Phase II, standardization and PCA must be fitted inside each development training fold, and the component count must be selected without using the frozen Phase I holdout as a new tuning set.

---

## 5. Experimental design and leakage prevention

### 5.1 The learning problem in mathematical form

For molecule $i$, let the descriptor vector be $x_i\in\mathbb{R}^p$, where $p$ is 5, 12, 28 or 156 depending on the experiment. The published parameter vector is

$$
y_i=(m_i,\sigma_i,(\epsilon/k_B)_i).
$$

The learning system estimates three scalar functions:

$$
\widehat m_i=f_m(x_i),\qquad
\widehat\sigma_i=f_\sigma(x_i),\qquad
\widehat{(\epsilon/k_B)}_i=f_\epsilon(x_i).
$$

The final implementation fits one estimator per target. The models use the same feature columns and training identities, but each estimator has its own learned regression coefficients and intercept. This is simple and transparent; it does not directly account for the covariance among the three parameter-estimation errors. A multioutput or thermodynamically coupled loss is therefore a genuine Phase II opportunity.

### 5.2 The outer frozen split

The original baseline split was created at the molecule level. The final evaluator reconstructs the expected assignment from the original data sorted by `smiles`:

```python
sorted_data = data.sort_values("smiles").reset_index(drop=True)
train_indices, test_indices = train_test_split(
    np.arange(len(sorted_data)),
    test_size=0.20,
    random_state=42,
    shuffle=True,
)
```

The saved `results/predictions/molecule_split.csv` has the molecule identity and its `train` or `test` label. The evaluator compares the actual saved sets of identities with the sets generated by the original split procedure. It also checks for missing and duplicate identities, set equality between the data and split, the expected labels, and the exact counts. It refuses to proceed if the split has changed. Sorting the identities first makes the seeded split independent of accidental row ordering in the input CSV.

The 20% split yields 39 held-out molecules and 155 molecules for training and development. The split is a randomized molecule-wise holdout, **not a scaffold split, carbon-number extrapolation split, or guaranteed chemically dissimilar test**. Closely related structures can occur on both sides of this split. This is appropriate for the initial interpolation-oriented experiment, but it limits the generalization claim.

### 5.3 How development experiments were organized

Two complementary development protocols were used within the 155-molecule pool:

- **Training-only three-fold cross-validation:** compare parameter MAE and RMSE for candidate descriptor/model combinations. The richer comparison used `KFold(n_splits=3, shuffle=True, random_state=42)`. Each fold fits on approximately two-thirds of the pool and scores on the remaining third. The 39 final-test molecules are excluded.
- **Downstream development validation:** split the 155-molecule pool into 116 fitting molecules and 39 development-validation molecules using `train_test_split(..., test_size=0.25, random_state=17, shuffle=True)` on the sorted training pool. The initial integration sampled 12 of those 39 validation molecules using `random_state=23`; the extended experiment compared the shortlisted configurations on all 39.

The development-validation molecules belong to the same overall pool used for cross-validation. They are not a third independent population that remained untouched throughout all model research. Development evidence is used for selection and can itself acquire selection bias when many alternatives are tried. The independent assessment for Phase I is the *outer* frozen 39-molecule holdout.

```text
194 curated, unique molecules
|
+-- 155 training / development pool (outer split, seed 42)
|   |
|   +-- 3-fold parameter CV: compare representations and model families
|   |
|   +-- 116 development fitting / 39 development validation (seed 17)
|       +-- initial 12-molecule VLE pilot (seed 23)
|       +-- full 39-molecule VLE model comparison
|   |
|   +-- choose Ridge-5, then refit on all 155 molecules
|
+-- 39 frozen final-test molecules
    +-- evaluate the frozen model only after the selection decision
    +-- 4 reference-defined temperatures each = 156 attempted state pairs
```

The documented selection order reserves the final 39 for the completed evaluation. The original development scripts explicitly avoid fitting or evaluating on that set. The saved split and final configuration provide the code-level safeguards. This account does not independently audit every unrecorded exploratory action or notebook cell from the project's earliest days.

### 5.4 Why split by molecule rather than temperature?

The same molecule has the same three parameter labels at all temperatures. If four temperature observations for each molecule were randomly distributed across training and testing, the model could encounter a molecule during training and be evaluated on another state of the same molecule. That would test temperature interpolation or partial memorization rather than generalization to unseen molecular structures.

By separating the molecules before calculating their property curves, all four states of a held-out molecule remain on the evaluation side. This choice aligns the experimental design with the research question.

### 5.5 What counts as leakage in this project?

Data leakage occurs when information unavailable in the intended prediction setting, or information from an evaluation population, improperly influences the fitting or selection process. Relevant examples are:

| Potential leakage | Correct procedure in this study |
|---|---|
| Duplicate canonical identities across train and test | Deduplicate and validate disjoint molecule sets |
| Scaling using all 194 molecules before CV | Fit the scaler inside each appropriate training fold |
| Imputing features using full-dataset statistics | Fit the imputer only on the training portion |
| Passing published parameter columns into `X` | Use a fixed explicit descriptor allowlist |
| Choosing an algorithm or feature count because it scores well on final-test pressure | Choose using development results, then freeze |
| Adding new molecules and rebuilding the old split after inspecting final results | Preserve the old evaluation and establish a new Phase II protocol |
| Looking up fitted labels for reference EOS construction | Allowed for scoring, but never supply those labels to the ML predictor |

Generating deterministic RDKit descriptors for all molecules using only their individual structure is not the same as fitting a transformation to the full dataset. However, choices such as which descriptors to retain, scaling statistics, PCA loadings and hyperparameters should be decided using development information. The richer feature script's collision analysis explicitly used only the training identities.

The reference critical temperature introduces an important separate distinction: it is used to define the benchmark's state grid, not to fit the regressors. That is reference-dependent evaluation design rather than direct target leakage into the descriptor model. It must still be disclosed as a limitation of the overall structure-only prediction claim.

### 5.6 Why 156 state observations do not make a large test dataset

There are 39 independent molecular identities in the final test. Errors at four temperatures of the same molecule are correlated because they arise from a single predicted parameter triplet. Therefore, treating every state point as an independent observation would exaggerate the effective sample size.

The final evaluator reports both pooled comparable-state MAPE and per-molecule means. When each molecule contributes four valid states, their overall averages are equal. If solver failures cause different molecules to contribute different numbers of valid states, the two averaging schemes can differ. A later statistical interval should resample molecules as units rather than resampling 156 temperature rows independently.

---

## 6. Learning algorithms and preprocessing

### 6.1 Why start with a baseline?

An evaluation is not informative merely because a model generates a numerical score. A simple baseline provides a reference for how much the molecular representation and learning procedure actually improve prediction.

The final evaluator used `DummyRegressor(strategy="mean")` separately for each target. For a training set of $n$ molecules, its prediction is

$$
\widehat y_{\mathrm{mean}}=\frac{1}{n}\sum_{i=1}^n y_i.
$$

Every test molecule receives the same mean target prediction, regardless of structure. The baseline is the constant predictor that minimizes training squared error. A constant median predictor would instead minimize training absolute error; the specific Phase I baseline was the mean predictor.

The baseline is important because some parameters may vary less across the restricted chemical domain than others. A more complicated model should not be assumed valuable unless it can improve on a sensible simple alternative. The final evaluator compares Ridge and the mean baseline on **parameter MAE and RMSE**. It does not propagate the dummy parameter predictions through FeOs in the recorded final VLE comparison; do not claim that the final pressure MAPE was compared directly against a dummy-EOS pressure MAPE unless a separate, documented evaluation exists.

### 6.2 Ordinary least squares and Ridge regression

A linear predictor for one parameter has the form

$$
\widehat y=b+w^Tx.
$$

Ordinary least squares estimates the coefficients by minimizing the sum of squared residuals. Correlated inputs and a large number of features relative to the sample count can make the solution unstable. Molecular weight and carbon count, for example, share substantial size information in a saturated-hydrocarbon population.

Ridge regression adds an $L_2$ penalty to the coefficient vector [6]:

$$
\underset{w,b}{\operatorname{minimize}}\quad
\sum_{i=1}^n(y_i-b-w^Tz_i)^2+\alpha\lVert w\rVert_2^2,
$$

where $z_i$ is the preprocessed feature vector. The intercept is not part of the coefficient penalty in the usual scikit-learn configuration. With centered features and targets, the algebraic solution has the form

$$
\widehat w=(Z^TZ+\alpha I)^{-1}Z^Ty.
$$

The regularization term reduces sensitivity to poorly determined coefficient directions and shrinks coefficients toward zero. Ridge does not force most coefficients to be exactly zero, unlike the typical sparsity behavior of Lasso. It is especially attractive for Phase I because the population is small and the original descriptors represent smooth, physically plausible size and topology trends.

All recorded shortlisted Ridge configurations used `alpha=1.0`. This was a fixed experimental choice, not an extensively optimized hyperparameter shown to be globally best. A controlled development-only regularization sweep is an obvious future experiment.

### 6.3 Median imputation

The final and downstream development Ridge pipelines begin with `SimpleImputer(strategy="median")`. For a feature $j$, the median is learned from the training values of that feature and used to replace missing entries when transforming another sample.

The median is relatively robust to extreme values compared with the arithmetic mean. An imputer inside the pipeline also provides a consistent transformation contract. However, the final evaluator requires all five curated feature columns and the three parameter labels to be finite before fitting, so the recorded frozen table does not rely on the imputer to repair missing numerical values. It is a precautionary pipeline component, not evidence that missing descriptors were present or filled during the final run. Missing target labels must never be fabricated by this feature imputer.

### 6.4 Standardization: why it matters and how it was done

The final Ridge pipeline uses `StandardScaler()`, which transforms each feature using the training mean and standard deviation:

$$
z_{ij}=\frac{x_{ij}-\mu_{j,\mathrm{train}}}{s_{j,\mathrm{train}}}.
$$

This is particularly important for a coefficient-regularized model. If one feature has a natural range of hundreds and another has a range of a few units, the raw coefficient magnitudes needed to express an equally important relationship can differ substantially. Without scaling, a common $L_2$ penalty treats those coefficient scales unevenly.

The fitted scaler uses only the training data. Validation and test features are transformed using the same training statistics; they are not independently standardized. Scikit-learn handles zero-variance features without dividing by zero. Feature scaling preserves the distinction between the original descriptor columns; it does not rotate the data into principal components.

The downstream and final Ridge specification is explicit:

```python
model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    Ridge(alpha=1.0),
)
model.fit(train[FEATURES], train[target])
predicted = model.predict(test[FEATURES])
```

Because the entire pipeline is fitted to `train`, both learned transformations remain training-only. The richer parameter CV script used `make_pipeline(StandardScaler(), Ridge(alpha=1.0))` without an imputer and explicitly rejected nonfinite training inputs. These are slightly different implementation contexts, not contradictory descriptions. In both cases Ridge used training-fitted scaling. Tree estimators used the original finite numeric feature values without needing the same scaling step.

### 6.5 Random Forest regression

A decision tree partitions the feature space by learning threshold splits and predicts a value within each terminal region. A single deep tree can fit training data too closely. Random Forest averages predictions from multiple trees, generally using bootstrap sampling and randomized feature selection according to the estimator's configuration. Ensemble averaging can reduce the variance of an individual tree and capture nonlinear relationships and interactions among features.

The archived richer-comparison specification was:

```python
RandomForestRegressor(
    n_estimators=200,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)
```

Two hundred trees were used, each terminal leaf was required to contain at least two fitting observations, and a random seed was specified for repeatability. `n_jobs=-1` allows the estimator to use available CPU cores. Other settings follow the version of scikit-learn used in the environment unless explicitly overridden; the dependency lock is required for exact reproduction.

### 6.6 Extra Trees regression

Extra Trees (Extremely Randomized Trees) is another tree-ensemble algorithm. It introduces extra randomization into the splitting process, including random split thresholds for candidate features. In scikit-learn's usual Extra Trees configuration, training uses the whole available sample rather than bootstrap samples unless bootstrapping is explicitly enabled. Averaging randomized trees can capture nonlinear structure and improve generalization while reducing variance, but does not eliminate the possibility of overfitting or feature-irrelevant splits.

The archived configuration was:

```python
ExtraTreesRegressor(
    n_estimators=200,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)
```

Extra Trees is well suited to mixed numeric descriptors and binary fingerprints because it can learn interactions without requiring an explicitly linear relationship. It generally does not require standardization: threshold partitions are insensitive to ordinary monotonic rescaling of an input feature. Unlike a linear model, trees do not naturally extrapolate a smooth trend beyond the range represented by their training leaves.

### 6.7 Model comparison rationale

| Model | Intended role | Strengths | Relevant limitation |
|---|---|---|---|
| Mean baseline | Minimal non-structural benchmark | Transparent, deterministic given training labels | Ignores molecular differences |
| Ridge | Regularized linear baseline and final candidate | Small parameterized model, stable with correlated descriptors, interpretable inputs | Cannot learn arbitrary nonlinear graph relationships |
| Random Forest | Nonlinear ensemble candidate | Learns feature interactions and nonlinearity | Flexible splits can memorize small-sample patterns; weak extrapolation |
| Extra Trees | More randomized nonlinear ensemble candidate | Exploits richer descriptors/fingerprints and reduces individual-tree variance | More features can introduce redundant or weak signals; downstream performance is not guaranteed |

Gradient boosting, XGBoost, neural networks, graph neural networks, and direct property-prediction methods were discussed in the initial planning stage. There is no recorded completed Phase I result here establishing their performance. Their omission is not a failure: beginning with a working, auditable baseline was a deliberate project strategy.

---

## 7. Parameter-prediction experiments

### 7.1 Metrics used for the regression targets

For one parameter, let $e_i=\widehat y_i-y_i$. The two primary regression metrics were:

$$
\operatorname{MAE}=\frac{1}{n}\sum_i|e_i|,\qquad
\operatorname{RMSE}=\sqrt{\frac{1}{n}\sum_i e_i^2}.
$$

MAE measures the average absolute error in the target's original unit. RMSE weights large deviations more heavily. Both are nonnegative and lower is better. They should be interpreted separately for each target, because segment number, segment diameter and reduced energy have different scales and units. Summing their raw MAEs would create an arbitrary weighting dominated by the larger numerical scale of the energy parameter.

The coefficient of determination, $R^2=1-\mathrm{SSE}/\mathrm{SST}$, was considered in the early ML evaluation plan. It measures relative squared-error performance against a constant mean reference on the scoring data and may be negative on a test set. The archived richer-comparison and frozen final evaluator actually record MAE and RMSE. Do not invent a final $R^2$ score simply because it is a familiar regression metric.

### 7.2 Cross-validation implementation

The richer-comparison script sorted the dataset, verified the original 155/39 assignment, and constructed the following feature sets:

- `Enhanced_12`: original five plus seven topological descriptors.
- `Richer_28`: enhanced twelve plus sixteen additional descriptors.
- `Richer_28_Morgan128`: richer twenty-eight plus 128 Morgan bits.

For each feature set, target and model, `cross_validate` was called with the same three-fold shuffled `KFold` configuration. Scikit-learn returns negative values for error-based scorers because its scoring convention treats larger scores as better; the script negates those values back into positive MAE and RMSE. It records the mean and standard deviation across folds. The standard deviation of three folds describes fold-to-fold variability, not a formal confidence interval for generalization performance.

The output table `results/metrics/richer_model_comparison_cv.csv` contains columns such as `features`, `model`, `target`, `n_features`, `cv_mae_mean`, `cv_mae_std`, `cv_rmse_mean`, and `cv_rmse_std`. A separate configuration JSON records the seed, fold count, feature sets and model notes. Earlier five-versus-twelve-feature experiments were recorded in `enhanced_descriptor_cv.csv`. Training-versus-validation comparisons were also recorded for website analysis of possible overfitting; their exact row values should be obtained from `development_overfitting_check.csv` rather than reconstructed from memory.

### 7.3 What actually improved with richer representations?

The dated development findings recorded that adding Morgan fingerprints to the 28-descriptor Extra Trees model improved parameter-prediction MAE for every target:

| Target | Extra Trees, 28 features | Extra Trees, 156 features | Relative MAE reduction |
|---|---:|---:|---:|
| $m$ (dimensionless) | 0.40414 | **0.28474** | 29.5% |
| $\sigma$ (Å) | 0.08311 | **0.06848** | 17.6% |
| $\epsilon/k_B$ (K) | 8.91469 | **7.62831** | 14.4% |

These are means of training-pool cross-validation folds, not final holdout errors. The improvement percentages describe reductions in the displayed MAEs, not improvements in experimental VLE accuracy.

The same development record showed the opposite direction for Ridge when comparing 12 features with 156:

| Target | Ridge, 12 features | Ridge, 156 features |
|---|---:|---:|
| $m$ | **0.34703** | 0.43646 |
| $\sigma$ (Å) | **0.09243** | 0.10772 |
| $\epsilon/k_B$ (K) | **10.15147** | 10.26883 |

This is evidence that the effect of molecular representation depends on the learning algorithm. Adding fingerprints helped Extra Trees relative to its 28-feature version, while the higher-dimensional representation did not improve Ridge relative to its twelve-feature version. The Ridge comparison changes both added numerical descriptors and fingerprint bits; it does not isolate the effect of fingerprints alone.

### 7.4 Why more features did not automatically win

The first representation lost structural information through collisions. Reducing those collisions was desirable. Yet having the ability to distinguish more molecules does not guarantee that a model learns a relationship that generalizes.

The training pool contains 155 molecules. In three-fold CV a model trains on roughly 103 or 104 molecules in each fold. A 156-feature representation is relatively high-dimensional in this context. Some descriptors overlap strongly, some binary bits are rare, and a model may find relationships that are specific to the observed chemical series. These facts motivate concerns about estimation variance and overfitting, but they do not by themselves prove that Extra Trees overfit the training set. Proper evidence would compare train/validation gaps, repeated folds, performance by family and learning curves while holding model settings fixed.

The recorded parameter MAEs actually show that Extra Trees benefited from the richer representation. Therefore, saying that “Extra Trees performed worse because more features caused overfitting” is incomplete and may be misleading. Its **parameter** performance was relatively strong; its **downstream pressure** performance was worse than the selected Ridge model. Both the statistical learning objective and the nonlinear EOS mapping must be considered.

### 7.5 Why cross-validation did not directly select the final model

The preliminary ML metrics score $m$, $\sigma$ and $\epsilon/k_B$ independently. But the ultimate intended quantity is the property obtained when the **three predicted values are used together**. An equal-sized change in different parameters can have very different effects on pressure, and errors may interact or compensate. The downstream evaluation was introduced precisely because the strongest marginal regression scores need not identify the best thermodynamic model.

This leads to the project's central methodological decision: use parameter CV to understand and shortlist candidate representations, but choose the final configuration using the downstream development objective that matches the scientific use case.

---

## 8. FeOs integration and downstream evaluation

### 8.1 Why FeOs was selected

FeOs (Framework for Equations of State and Classical Density Functional Theory) provides an established thermodynamic implementation in Rust with a Python interface [3]. It supplies PC-SAFT EOS construction, critical-point calculations and pure-component phase-equilibrium solvers. Using the existing solver avoided the need to independently implement every PC-SAFT expression and iterative numerical phase-equilibrium method as part of a one-semester ML project.

This was a deliberate division of responsibilities:

- **RDKit:** molecular representation.
- **Scikit-learn:** supervised parameter estimation.
- **FeOs:** thermodynamically consistent property calculation within the chosen EOS.
- **Python data tooling:** matching, validation, storage and metrics.

The project did not train FeOs, alter its thermodynamic equations, or treat the ML estimator as a replacement for the equilibrium solver.

### 8.2 Matching the original published parameter records

The original JSON records contain molecule identifiers, fitted parameters and the metadata required by FeOs. Matching only a display name can be unreliable because names can vary. The implementation builds a lookup indexed by canonical isomeric SMILES, excluding records with additional EOS terms and invalid structures. For a curated molecule, it selects a record whose three published labels agree with the curated labels to within an absolute difference of $10^{-4}$ for each target.

The final evaluator raises a clear error if no matching record exists. If more than one record matches within tolerance, it logs a reference note and uses the first. The older development scripts similarly match label values, while some later density/sensitivity code requires exactly one match. This is an important distinction: a robust future data pipeline should explicitly resolve duplicate parameter records and retain their source identifiers, rather than relying on ordering.

Matching published labels is legitimate for building the **reference** EOS and scoring. It would not be legitimate to pass those labels into the ML model. The fitting loop uses only the designated descriptor columns; reference lookup happens separately. This also clarifies that constructing the predicted EOS in the benchmark relies on the original record metadata, not on a fully implemented arbitrary-SMILES inference service.

### 8.3 Constructing the reference and predicted EOS objects

The archived implementation uses a deep copy of the original JSON record. It leaves the original untouched and, for the predicted EOS only, substitutes the predicted parameter triplet:

```python
def make_eos(record, parameters=None):
    updated = copy.deepcopy(record)
    if parameters is not None:
        updated.update({name: float(parameters[name]) for name in TARGETS})
    pure = feos.PureRecord.from_json_str(json.dumps(updated))
    return feos.EquationOfState.pcsaft(feos.Parameters.new_pure(pure))
```

Thus the two EOS objects use consistent source metadata and the same software implementation, with the three fitted parameters being the controlled difference. The final code calls `feos.State.critical_point(ref_eos)` to determine the reference critical temperature in kelvin. Each required temperature is calculated by multiplying it by the fixed fraction.

### 8.4 Solving coexistence and converting units

For each reference/predicted EOS and absolute temperature, the final evaluator calls:

```python
eq = feos.PhaseEquilibrium.pure(
    eos, temperature_or_pressure=float(temperature_k) * si.KELVIN
)
pressure = float(eq.liquid.pressure() / si.BAR)
density = float(eq.liquid.mass_density() / (si.KILOGRAM / si.METER**3))
```

The `si_units` library attaches and converts physical units, reducing the risk of treating pascals as bar or molar density as mass density. Dividing the dimensioned value by the desired unit yields the numerical value in that unit. The Python interface can differ across FeOs releases: one archived development-density implementation accessed `mass_density` as an attribute, whereas the final evaluator calls `mass_density()`. Preserve the version-compatible implementation and requirements that produced the final run; do not infer that an API change is harmless just because the module imports successfully.

### 8.5 Numerical success, invalid predictions, and failure handling

Ridge does not mathematically constrain its outputs to be positive. The implementation explicitly checks that the predicted parameters are finite and strictly positive before constructing a predicted EOS. It does not silently clip them to a small value to conceal model failure.

The evaluator also checks the computed pressure and mass density for finite positive values. Exceptions during reference construction, critical-point calculation, predicted EOS construction or equilibrium calculation are captured in status fields. A failed state receives missing values rather than an invented number. Every attempted condition is retained in the output table. Means are calculated on comparable successful states and the failed counts are reported separately.

This prevents a model with poor numerical robustness from appearing accurate simply because difficult cases disappeared from the dataset. Even so, an average conditional on successful states must be interpreted together with the success rate. Phase I's final evaluation has 156/156 comparable conditions, so no final errors were omitted due to a failed comparison.

### 8.6 Property error metrics

For a property $q$ (pressure or saturated-liquid density) with positive reference value $q_{\mathrm{ref}}$, the absolute percentage error (APE) is

$$
\mathrm{APE}(q)=100\frac{|q_{\mathrm{ML}}-q_{\mathrm{ref}}|}{q_{\mathrm{ref}}}.
$$

MAPE is the mean of valid state-level APEs. The code also computes per-molecule mean APE and the median of those molecule-level means. Absolute percentage errors ignore the direction of a prediction error; for signed bias one should separately examine $100(q_{\mathrm{ML}}-q_{\mathrm{ref}})/q_{\mathrm{ref}}$ or log ratios.

Percentage error makes it possible to compare pressure deviations across different molecular sizes and temperatures, but can heavily weight small reference pressures. An absolute error in bar, log-pressure error, and molecule-level distributions are useful complementary metrics. Neither pressure MAPE nor density MAPE should be described as a classification accuracy, and $100-\mathrm{MAPE}$ is not a scientifically meaningful accuracy score for this problem.

### 8.7 The initial 12-molecule development pilot

The first thermodynamic milestone was `src/integrate_ridge_feos.py`. It fitted three Ridge-5 models on the 116 development-fitting molecules and selected 12 development-validation molecules by the fixed sample seed. Four temperatures were calculated per molecule, resulting in 48 attempted pressure pairs. The recorded run completed all 48 comparisons.

The purpose was to validate the complete ML-to-EOS pathway before investing in a broader comparison. It established that parameter predictions could be consumed by FeOs and used to generate nontrivial phase-equilibrium curves. It did not evaluate the frozen final-test molecules.

When the three shortlisted configurations were compared on that same 12-molecule sample, a recorded terminal output on 1 November showed:

| Candidate | Comparable pressure states | Macro mean molecule pressure APE | Median molecule pressure APE |
|---|---:|---:|---:|
| Ridge-5 | 48/48 | **11.152553%** | 8.066146% |
| Ridge-12 | 48/48 | 20.437991% | 17.672565% |
| Extra-Trees-156 | 48/48 | 25.655224% | 17.220760% |

The comparison script includes a safeguard: if the earlier Ridge-5 CSV exists, it joins the two runs on molecule and temperature fraction and checks that predicted parameters and reference/predicted pressures agree numerically. This provides continuity between the pilot and the model-comparison experiment.

The pilot values should not be substituted for the larger development or final-test results. Twelve validation molecules provide a small and potentially unrepresentative sample.

### 8.8 Worked example from the actual pilot: cyclopropane

The recorded development output contains a concrete example for cyclopropane (`C1CC1`). This is a development molecule, not a worked example generated from the held-out test.

| Parameter | Published reference | Ridge-5 prediction | Signed difference |
|---|---:|---:|---:|
| $m$ | 1.855120 | 1.555654 | -0.299466 |
| $\sigma$ (Å) | 3.475570 | 3.838220 | +0.362650 |
| $\epsilon/k_B$ (K) | 232.785010 | 263.775351 | +30.990341 |

For this molecule the reference EOS critical temperature was approximately 404.025908 K. At the four chosen fractions, the reference and Ridge-5 pressures were:

| Fraction of reference $T_c$ | Temperature (K) | Reference pressure (bar) | Ridge-5 pressure (bar) | Pressure APE |
|---:|---:|---:|---:|---:|
| 0.65 | 262.616840 | 2.402871 | 1.798991 | 25.131598% |
| 0.70 | 282.818135 | 4.661555 | 3.487689 | 25.181857% |
| 0.75 | 303.019431 | 8.229458 | 6.157588 | 25.176260% |
| 0.80 | 323.220726 | 13.496967 | 10.101323 | 25.158574% |

To see the actual calculation at $0.75T_c$, use the original unrounded values (or the rounded values above to obtain approximately the same result):

$$
T=0.75(404.025908)\approx303.019431\ \mathrm{K},
$$

$$
\mathrm{APE}=100\frac{|6.157588-8.229458|}{8.229458}\approx25.1763\%.
$$

This example shows that the ML model can estimate a coherent temperature-dependent curve even though the predicted parameters are not exact. The same three predicted values are used for every state. The four pressure predictions are all lower than the reference, while some individual parameter errors are positive and another is negative. One cannot determine the contribution of each parameter just by looking at its absolute error. That motivates the sensitivity analysis in the next chapter.

The recorded Ridge-12 result for the first cyclopropane state was 3.670535 bar against the same 2.402871 bar reference, with 52.756260% APE. That illustrates how changing the representation within the same Ridge family can change the downstream pressure error and even its direction. A single molecule is explanatory evidence, not a basis for final model selection.

### 8.9 Full 39-molecule development model comparison

To avoid relying on the small pilot sample, the evaluation was expanded to all 39 development-validation molecules. The final configuration records the selected development pressure MAPEs to four decimal places:

| Model and representation | Mean development saturation-pressure APE |
|---|---:|
| **Ridge-5** | **16.2203%** |
| Ridge-12 | 17.9553% |
| Extra-Trees-156 | 25.9094% |

All three models were evaluated using the same development split and reference-defined temperature protocol. The full development comparison therefore supports the decision to select Ridge-5 for the saturation-pressure objective. The precise per-molecule and full metric tables should be recovered from `results/predictions/development_model_vle_curves_all39.csv` and `results/metrics/development_model_vle_comparison_all39.csv`.

The result is not proof that Ridge is better than all tree models or that five descriptors are mathematically optimal. It establishes the best observed downstream performance among these three evaluated configurations. In particular, Ridge-5 versus Ridge-12 is a useful within-family feature comparison; Ridge-5 versus Extra-Trees-156 changes the model family and representation simultaneously.

### 8.10 Additional saturated-liquid-density evaluation

After pressure evaluation, the project extended the analysis to liquid density. The archived `evaluate_development_density.py` uses the already saved predictions from the full 39-molecule development pressure comparison rather than retraining models. It checks that the source contains the correct development identities, all three model configurations, four temperature fractions, and no duplicated model/molecule/state rows. It constructs each reference EOS and each predicted EOS and calculates mass density at the same states, while checking that the pressure recalculations remain consistent with the saved pressure results.

This preserves comparability: differences in density arise from the same parameter predictions used for pressure, not from another model fit. The expected output files are `development_density_curves_all39.csv` and `development_density_summary_all39.csv`. The exact development-density summary values were not available in the reviewed archive, so they are not assigned invented numbers here. The recorded final test contains verified density results, reported in Chapter 10.

The selection criterion was development saturation-pressure error. Density was an important additional outcome and limitation check, not a hidden second criterion optimized against the final test.

---

## 9. Sensitivity analysis and the central scientific finding

### 9.1 Why parameter MAE and property MAPE can disagree

Write the EOS pressure calculation schematically as

$$
P_{\mathrm{sat}}=F(T;m,\sigma,\epsilon/k_B).
$$

A regression metric measures a distance between the predicted and reference values of one input to $F$. The downstream property metric measures a distance after the nonlinear function has acted on all three inputs together. There is no theorem requiring a smaller MAE for each input to produce a smaller average pressure MAPE.

Several mechanisms can cause a disagreement:

- The pressure may be much more sensitive to one parameter than another at a given temperature.
- The relative errors, rather than errors in the raw units, may matter to the property calculation.
- Errors in two parameters can compensate for each other or reinforce each other.
- Two models with similar marginal error distributions can make different joint errors on individual molecules.
- The sensitivity itself can change across chemical structures and temperatures, and the mapping may become highly nonlinear near problematic states.

This is why the model that best predicts individual fitted parameters is not necessarily the best choice when the parameters are intended for a physical solver.

### 9.2 Logarithmic sensitivity

The archived `analyze_pcsaft_sensitivity.py` examines local pressure sensitivity at a fixed absolute temperature corresponding to $0.75T_{c,\mathrm{ref}}$. For each parameter $\theta_j\in\{m,\sigma,\epsilon/k_B\}$, it calculates the dimensionless local sensitivity

$$
S_j=\left.\frac{\partial\ln P_{\mathrm{sat}}}{\partial\ln\theta_j}\right|_{T,\theta_{-j}}.
$$

The use of logarithms makes the sensitivity a relative quantity: approximately, a 1% increase in a parameter produces an $S_j$ percent change in pressure for a sufficiently small perturbation, with other parameters fixed. A positive sensitivity indicates that a local increase in the parameter increases pressure; a negative sensitivity indicates the opposite. A larger absolute sensitivity means pressure is locally more responsive to relative changes in that parameter.

The code perturbs one reference parameter at a time by $\delta=0.01$ (±1%), leaving the other two and the temperature unchanged. It computes pressures $P_+$ and $P_-$ and approximates the derivative with

$$
S_j\approx\frac{\ln(P_+/P_-)}{\ln((1+\delta)/(1-\delta))}.
$$

The script uses five development molecules: cyclopropane, cyclobutane, 4-methyltridecane, decane, and 1,1,3-trimethylcyclohexane. It checks reference-record consistency, the saved pressure value, and the presence of all three candidate-model rows at the chosen temperature. The outputs are `development_pressure_sensitivities.csv` and `development_pressure_error_decomposition.csv`.

This is a local, one-at-a-time diagnostic on selected development molecules, not a global uncertainty analysis or proof of a universal physical sensitivity sign.

### 9.3 First-order decomposition of the property error

For predicted parameters $\widehat\theta_j$ and reference values $\theta_j$, the logarithmic pressure ratio is approximated as

$$
\ln\frac{P_{\mathrm{ML}}}{P_{\mathrm{ref}}}
\approx\sum_j S_j\ln\frac{\widehat\theta_j}{\theta_j}.
$$

The individual signed terms on the right are the first-order contributions. The difference between the actual logarithmic pressure ratio and this sum is the linearization residual. A large residual indicates that a local first-order expansion is insufficient for the actual parameter deviations or that the property calculation is strongly nonlinear over the perturbation region.

For illustration only, suppose two parameter errors contribute +0.10 and -0.08 to the log pressure ratio and the third contribution is negligible. Their sum is +0.02, corresponding to a much smaller pressure change than either contribution alone. If both had the same sign, the errors would reinforce each other. This example explains the mechanism mathematically; it is not an extra measured Phase I result.

A serious interpretation requires the signed numerical sensitivity table and the actual joint parameter predictions. The original numerical sensitivity rows are not available in the reviewed archive, so no new sensitivity magnitudes are claimed in this document.

### 9.4 Why pressure error was larger than density error

The final test pressure MAPE is about 20.54%, whereas the density MAPE is about 2.66%. Pressure and density respond differently to changes in the molecular parameters, and saturation pressure can be strongly affected by the balance of repulsive and attractive contributions and by shifts in phase equilibrium. Density depends substantially on packing and the liquid coexistence state. Relative percentage errors also use different reference scales.

The observed disparity is consistent with the need for property-specific evaluation and with the local sensitivity investigation. It does not prove that density is universally insensitive to the parameters, nor establish a single cause for every pressure outlier. A full quantitative explanation would evaluate sensitivities for both properties across the full molecule and temperature distribution and analyze the joint error covariance.

### 9.5 What the Extra Trees result really means

Extra Trees-156 gave strong training-only parameter MAE results, but the full development VLE comparison yielded a higher pressure MAPE than Ridge-5. The scientific conclusion is not “trees are bad” or “fingerprints are bad.” The conclusion is that **the chosen representation and learning objective must be evaluated in the context of the downstream physics**.

Possible contributing factors are the small sample size, feature redundancy, tree-ensemble inductive bias, molecule-specific errors, and differing patterns of parameter-error compensation. These are hypotheses that warrant further controlled experiments. No single explanation has been isolated as causal. The Phase I decision uses the observed development pressure error, which is a sufficient operational reason to choose Ridge-5 without claiming universal superiority.

---

## 10. Final frozen evaluation and results

### 10.1 Freezing the model

After the development comparison, the project selected the original five descriptors, median-imputation and standardization pipeline, and Ridge regression with `alpha=1.0` for each of the three targets. That choice was based on development saturation-pressure performance, not the later holdout metrics.

The final script `src/final_holdout_evaluation.py` makes this specification explicit. It supports two mutually exclusive modes:

- `--preflight`: check inputs, numeric validity, split identity and matching reference records without fitting or calculating final-test properties.
- `--run-final`: perform the frozen assessment and write the final artifacts only if they do not already exist.

The one-time evaluator refuses to proceed if any of its six principal output files already exist. This protects the completed evaluation from accidental overwriting and discourages repeatedly inspecting the held-out data during model selection. The appropriate way to verify the same frozen model after completion is the separate isolated reproducibility command, not deletion of the saved results.

### 10.2 Exact sequence of the final evaluator

1. Confirm the existence of the curated CSV, raw parameter JSON and frozen split CSV.
2. Verify unique molecular identities, exact set equality, numeric feature/target validity, positive published labels, and the original seeded split.
3. Match all held-out reference records using canonical SMILES and published target values.
4. Refit three Ridge-5 pipelines on all 155 training/development molecules.
5. Fit three mean-prediction baseline regressors on the same 155 molecules.
6. Predict $m$, $\sigma$ and $\epsilon/k_B$ for the 39 held-out structures, retaining reference and baseline values for parameter scoring.
7. Calculate each molecule's reference critical temperature and the four common absolute temperatures.
8. Construct the reference and predicted EOS objects; reject invalid predicted parameters instead of silently clipping them.
9. Calculate saturation pressure and saturated-liquid density for both EOS objects at every attempted condition.
10. Retain per-state results and failure statuses, aggregate parameter errors and VLE property errors, save the model configuration and SHA-256 input hashes, and write the fitted estimators with joblib.

This sequence distinguishes the data used to fit the regressors from the reference information used to construct the evaluation. It also produces machine-readable evidence rather than relying only on printed headline results.

### 10.3 Final numerical results

| Quantity | Value |
|---|---:|
| Training/development molecules used for final fit | 155 |
| Held-out molecules | 39 |
| Attempted state pairs | 156 |
| Successful reference equilibrium evaluations | 156 |
| Successful predicted equilibrium evaluations | 156 |
| Comparable pressure values | 156/156 |
| Comparable saturated-liquid-density values | 156/156 |
| Failed pressure comparisons | 0 |
| Failed density comparisons | 0 |
| Mean saturation-pressure APE | **20.544767%** |
| Mean saturated-liquid-density APE | **2.663745%** |

The final pressure MAPE is larger than the 16.2203% development score, which is plausible on unseen molecules and illustrates why development performance must not be treated as the final generalization estimate. The test population differs from the development population, and the final model is refitted on more data. The difference alone does not establish a statistically significant performance change or quantify the amount of overfitting.

### 10.4 Final baseline comparison and difficult molecules

The final evaluator reports MAE and RMSE for both Ridge-5 and the mean baseline, separately for each parameter. The public README explicitly acknowledges that the Ridge model's segment-diameter RMSE was slightly worse than the mean baseline. The historical record gives approximate values of **0.1755 Å** for Ridge and **0.1727 Å** for the mean baseline. Treat these as rounded historical values; verify the exact entries in `final_test_parameter_metrics.csv` before reprinting additional decimal places.

This matters because a useful model should not be described as uniformly better than the baseline when one of the target metrics does not improve. The full six model/target metric rows remain the proper source for a complete baseline comparison. The archive reviewed here did not contain that original CSV, so a complete numeric table has not been reconstructed from guesses.

The per-molecule analysis also retained difficult structures. Cycloheptane had approximately **87% mean pressure APE** across its four final-test conditions, according to the README and project records. It was not removed to improve the reported mean. A future analysis should investigate the exact predicted/reference parameters, chemical representation, signed errors, temperature behavior, and nearby training structures. It should not tune the Phase I model directly to this held-out molecule.

### 10.5 Meaning and limitations of the verified result

A statement such as “the model predicts experimental vapor pressure with 20.54% error” would be false for this benchmark. The correct claim is that, **on the reserved 39-molecule set and the specified reference-derived temperature grid, the selected Ridge-5 parameters produced FeOs/PC-SAFT saturation-pressure calculations differing on average by 20.54% from the published-parameter PC-SAFT reference, with 2.66% corresponding liquid-density error.** All attempted states were numerically comparable.

Nor should 156/156 be called 100% model accuracy. It means that valid reference and predicted property calculations were available for every attempted state under the evaluator's validity criteria. It is possible to converge successfully to a prediction far from the reference, as the outlier illustrates.

### 10.6 Frozen artifacts and what each contains

| Relative path | Contents |
|---|---|
| `results/predictions/final_test_parameters.csv` | 39 identities; reference, Ridge-predicted and mean-baseline values of the three parameters |
| `results/predictions/final_test_vle_curves.csv` | 156 molecule/temperature rows; reference and predicted pressure and density, absolute percentage errors, reference and predicted status, parameter values and temperature metadata |
| `results/metrics/final_test_parameter_metrics.csv` | MAE and RMSE for Ridge-5 and mean baseline by parameter |
| `results/metrics/final_test_thermo_summary.csv` | Overall counts, state-level mean APEs, median molecule-level errors and failed comparison counts |
| `results/metrics/final_test_per_molecule.csv` | Attempted and comparable states per molecule, mean pressure and density APEs |
| `results/metrics/final_test_config.json` | Frozen model, selection rationale, target/feature list, split seed, temperature fractions, input SHA-256 digests and caveats |
| `results/models/final_Ridge_5_m.joblib` | Serialized fitted preprocessing and Ridge model for $m$ |
| `results/models/final_Ridge_5_sigma.joblib` | Serialized fitted pipeline for $\sigma$ |
| `results/models/final_Ridge_5_epsilon_k.joblib` | Serialized fitted pipeline for $\epsilon/k_B$ |

The output paths and contents are specified in the archived evaluator. Their actual current tracking status should be checked in the repository. A serialized model is convenient for prediction but is not the only means of reproducing a simple deterministic regression: the original inputs, fitting specification and environment are more important. Only load joblib artifacts from trusted sources, because Python object serialization can execute code during deserialization.

The key configuration fields include `source_dataset_sha256`, `frozen_split_sha256`, `raw_pcsaft_sha256`, `chosen_model`, `features`, `target_parameters`, and `temperature_fractions_of_reference_Tc`. These fields tie the scientific results to a specific input state. Do not revise the recorded hashes merely to make a newly changed dataset pass a check.

---

## 11. Software, implementation, and repository architecture

### 11.1 Why these libraries were used

The project's main scientific work was executed in Python. The relevant library roles are listed below. This is a description of the actual archived implementation, not an attempt to guess package versions that might be installed today.

| Library or tool | Role in Phase I | Important implementation details |
|---|---|---|
| Python | Orchestration of dataset handling, learning, thermodynamics and evaluation | Isolated `.venv` in the original Windows development environment; scripts use paths relative to the project root |
| NumPy (`numpy`) | Numeric arrays, finite-value checks, fingerprint arrays and aggregations | `np.isfinite`, `np.allclose`, index arrays; descriptor matrices passed to estimators |
| pandas (`pandas`) | Tabular data, CSV input/output, joins, grouping and aggregation | One-to-one joins on `smiles`, duplicate checks, per-molecule error aggregation |
| RDKit (`rdkit`) | SMILES parsing, chemical validation, canonicalization, graph descriptors and Morgan fingerprints | `Chem`, `Descriptors`, `rdFingerprintGenerator`, `DataStructs` |
| scikit-learn (`sklearn`) | Supervised-learning estimators, training/validation split, CV and preprocessing | `Ridge`, `RandomForestRegressor`, `ExtraTreesRegressor`, `DummyRegressor`, `SimpleImputer`, `StandardScaler`, `make_pipeline`, `KFold`, `cross_validate` |
| FeOs (`feos`) | PC-SAFT EOS construction, critical-point and phase-equilibrium calculations | `PureRecord`, `Parameters`, `EquationOfState.pcsaft`, `State.critical_point`, `PhaseEquilibrium.pure` |
| si-units (`si_units`) | Explicit thermodynamic units and conversions | Kelvin, bar and kg/m³; the distribution name is `si-units` |
| joblib (`joblib`) | Saving fitted scikit-learn pipelines | Separate model artifact for each parameter; environment compatibility matters when loading |
| Matplotlib (`matplotlib`) | Development VLE plots and report figures from saved experiment data | Plotting script exports pressure-vs-temperature example; report generator uses noninteractive `Agg` backend and saves PNG/SVG figures |
| Python standard library | File management, metadata, hashes, error handling and verification | `pathlib`, `json`, `copy`, `hashlib`, `math`, `argparse`, `csv`, `subprocess`, `tempfile`, `shutil`, `importlib`, `urllib.request` |
| Git and GitHub | Version control and sharing of code, data and scientific evidence | Saved input files, fixed split, explicit commits, public repository |
| HTML, CSS, JavaScript, SVG | Interactive research presentation | Static frontend; reads exported JSON and renders charts, filtering and comparisons in the browser |
| GitHub Pages | Hosting the static website | Published `docs/` content, not a Python inference server |
| IBM Plex Sans / Carbon-inspired styles | Consistent visual language for the final website design | Rectangular cards, restrained colors, theme-aware typography and responsive layouts |
| `uv` | Proposed interpreter and dependency setup for cross-platform reproduction | Python 3.11 environment in the documented macOS/Linux installation route; cross-platform runs remain unverified |

The proposal also listed notebooks, Google Colab, possible gradient boosting, `chemicals`/`thermo` property correlations and Plotly.js as expected or optional tools. The archived final scientific evaluator establishes the actual dependency stack above; those proposal tools should not be presented as necessary dependencies or completed experiments without checking the corresponding source. The Carbon design's archived chart code uses browser SVG rather than requiring Plotly.js for its main interactions.

The project did not require GPU training for the selected Ridge and tree models. FeOs does computational thermodynamics using its compiled implementation. Python calls coordinate the calculations. Exact package versions should be taken from the working `requirements.txt`, `requirements-lock-windows.txt`, and captured environment logs. Both requirement files are listed in the public repository root, but their contents were not retrieved in this review. Pinning to a guessed modern release could break API compatibility or change numerical output.

### 11.2 How the code is organized

The public repository root was accessible during preparation of this report and listed `data/`, `src/`, `results/`, `scripts/`, `docs/`, `references/`, `notebooks/`, `tests/`, `docs-carbon/`, `docs-original/`, the README, project log, reproducibility guide and requirement files. The following map describes the scientific artifact relationships. Paths are relative to the repository root; check the current Git tree to locate any renamed or untracked files.

```text
es335-ml-pcsaft/
  README.md                        Quick overview and project links
  PHASE_1_TECHNICAL_REPORT.md        This historical and technical reference
  REPRODUCIBILITY.md                Environment and verification instructions
  PROJECT_LOG.md                    Project activity record
  requirements.txt                  Declared Python dependencies
  requirements-lock-windows.txt     Windows dependency environment record
  data/
    raw/esper2023.json              Published parameter collection
    processed/
      hydrocarbons_initial.csv      Frozen 194-molecule dataset + five features
      hydrocarbons_enhanced.csv     Twelve-feature representation
      hydrocarbons_richer.csv       Twenty-eight descriptors + Morgan bits
  src/                             Scientific scripts (curation, ML, EOS, exports)
  results/
    predictions/                   Frozen split, parameter predictions, VLE rows
    metrics/                       CV results, summaries, configurations, diagnostics
    models/                        Serialized model pipelines, if retained
    figures/                       Generated scientific plots, if retained
  scripts/verify_reproducibility.py Standalone verification and isolated rerun
  references/                       Scientific notes, sources, AI disclosure
  notebooks/                        Exploratory work, where retained
  tests/                            Test files, where retained
  docs/                             Published static research website
    index.html
    assets/                         CSS and JavaScript
    data/results.json              Export of saved scientific outputs
  docs-carbon/                     Historical alternative website source
  docs-original/                   Historical original website source
```

Do not mistake this conceptual dependency map for proof that every generated file currently exists in the public repository. In particular, generated feature tables, figures, serialized models and historical website data may be intentionally ignored by Git. Their regeneration and accessibility must be explicitly tested if they are required by a reproduction path.

### 11.3 Script-level reading guide

Read the code in roughly this order if maintaining or extending the project. In a fresh checkout, inspect each script and its inputs before executing it; development scripts may write or replace development CSVs.

| Script or recorded artifact | Purpose | Key output or safeguard |
|---|---|---|
| Original curation/descriptor implementation | Build the initial saturated C3–C20 dataset | The exact original source must be retrieved to audit raw-to-curated reconstruction |
| `src/train_baselines.py` | Original regression baseline workflow and seeded molecule split, as referenced by later code | `molecule_split.csv`; later evaluator verifies its exact split |
| `src/build_enhanced_features.py` | Extend the five original features to twelve, as referenced by `build_richer_features.py` | `hydrocarbons_enhanced.csv` |
| `src/integrate_ridge_feos.py` | Initial Ridge-5 pressure pilot on 12 development molecules | `development_vle_curves.csv`, `development_vle_summary.csv` |
| `src/plot_development_vle.py` | Plot one valid development molecule's reference and ML pressure curves | `development_vle_example.png` |
| `src/build_richer_features.py` | Append 16 numeric descriptors and 128 Morgan bits; analyze collisions | `hydrocarbons_richer.csv`; validates 194 molecules and frozen split |
| `src/compare_richer_models.py` | 3-fold, training-only comparison of 12/28/156-feature representations and three model families | `richer_model_comparison_cv.csv`, corresponding config JSON |
| `src/audit_expansion_candidates.py` | Identify new chemical candidates without changing the original population | `expansion_candidate_audit.csv` |
| `src/compare_development_vle_models.py` | Shortlisted EOS comparison on the original 12-molecule pilot | Three-model curves and summary, previous Ridge consistency check |
| `src/compare_development_vle_models_all39.py` | Extended comparison on all 39 development-validation molecules, as referenced by later scripts and README | `development_model_vle_curves_all39.csv`, `development_model_vle_comparison_all39.csv` |
| `src/evaluate_development_density.py` | Compute saturated-liquid density at the previously evaluated states | Development-density curves/summary, pressure consistency check |
| `src/analyze_pcsaft_sensitivity.py` | ±1% parameter perturbations and first-order pressure error decomposition | Sensitivity/decomposition CSVs |
| `src/final_holdout_evaluation.py` | Frozen Ridge-5 fit, final test, artifact storage | Preflight, overwrite guard, exact split checks, SHA-256 hashes and final metrics |
| `src/export_website_data.py` | Convert recorded experiment evidence to static frontend JSON | `docs/data/results.json`; does not train or solve PC-SAFT |
| `src/render_model_figures.py` | Generate report-ready figures from exported recorded data | PNG and SVG plots under `results/figures/` |
| `scripts/verify_reproducibility.py` | Validate required files, input hashes, saved metrics and scientific imports; independently rerun the frozen evaluator in isolation | Explicit PASS/FAIL, no original-output replacement |

The original baseline, enhanced feature generator and full `all39` comparison are referenced by the available sources but were not individually available for complete code review in this retrospective. Their exact implementations should be inspected when extending Phase II. The documented scripts are not interchangeable; for example, the archived `compare_development_vle_models.py` explicitly selects 12 validation molecules, whereas the later density/sensitivity analyses expect the `all39` module and the full 39-molecule outputs.

### 11.4 Design principle: preserve data, code and configuration separately

A scientific project needs more than a notebook with printed numbers. The design separates raw published records, curated inputs, generated representations, a fixed split, predictions, summary metrics, configurations and visualizations. Each artifact serves a different purpose. Keeping a configuration JSON with model settings and checksums allows a later reader to determine exactly what was evaluated rather than merely trust a figure. Similarly, keeping per-state output and per-molecule summaries allows inspection of the errors that the aggregate metrics hide.

---

## 12. Reproducing and auditing Phase I

### 12.1 Define the level of reproducibility before making a claim

There are several increasingly demanding checks, and passing one does not automatically establish the next:

| Level | What is verified | Recorded Phase I status |
|---|---|---|
| Display reproduction | The frontend serves saved results | Website packages and local rendering were developed and tested; latest live deployment not independently fetched in this review |
| Frozen-input provenance | The exact raw JSON, curated CSV and split match the stored hashes | **Passed** in original Windows terminal evidence |
| Scientific recomputation | Fit the frozen model and recompute the held-out metrics from the original curated inputs | **Passed** in an isolated temporary directory in the original Windows environment |
| Fresh public clone | All necessary files and the exact code are retrievable from a clean Git checkout | Public root verified; complete clone and rerun not independently established here |
| Cross-platform scientific recomputation | Dependency installation and rerun on a clean macOS, Ubuntu or Arch Linux system | Instructions prepared; not confirmed tested end to end |
| Full raw-to-curated reconstruction | Recreate the original 194-row table and its exact descriptors from the raw published file | Requires inspection of the original preprocessing code and matching output hash |

This distinction is essential. A frozen scientific rerun starting with a valid curated table is strong evidence for the model-and-EOS portion of the workflow. It is not identical to reproducing the entire curation, every development experiment, the final website, and all supported operating systems from scratch.

### 12.2 Start from the correct repository and record the commit

```bash
git clone https://github.com/naivvaghela-nv/es335-ml-pcsaft.git
cd es335-ml-pcsaft
git rev-parse HEAD
git status -sb
```

The Git commit identifies the code and tracked inputs being tested. A successful test of a modified local working tree is not proof that a public checkout will behave identically. Use a clean checkout when testing the submitted or archived Phase I revision. Do not publish the entire working directory indiscriminately; a local `.venv`, backups, temporary outputs, credentials and irrelevant generated files should not be blindly added.

### 12.3 Scientific environment setup

Follow [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the maintained operating-system-specific guide. The original Windows project used a virtual environment, with commands of the following form in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import feos, si_units, rdkit, numpy, pandas, sklearn, joblib; print('Imports OK')"
```

The archived macOS/Ubuntu/Arch guide proposes obtaining `uv` and creating a Python 3.11 environment, after installing OS-appropriate Git and prerequisite tools:

```bash
uv python install 3.11
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pip check
python -c "import feos, si_units, rdkit, numpy, pandas, sklearn, joblib; print('Imports OK')"
```

These are the documented setup routes, not a new successful installation claim. Use the actual tested dependency versions, record the Python version and `pip freeze`, and resolve native-wheel or ABI issues explicitly. In particular, the exact FeOs interface matters, and Linux ARM64 may require a different installation strategy. Do not upgrade FeOs or RDKit merely to make an import work and then claim byte-identical scientific reproduction without comparing results.

### 12.4 Check the exact frozen inputs

The final evaluator requires:

```text
data/raw/esper2023.json
data/processed/hydrocarbons_initial.csv
results/predictions/molecule_split.csv
```

The verifier also requires the evaluator, stored config, final curves and recorded metric files for scientific comparison. Run the standard-library-only file/hash audit first; this can reveal missing data even before all scientific libraries are installed:

```bash
python scripts/verify_reproducibility.py check --scope science --no-imports
```

The original local terminal output explicitly reported a PASS for all three SHA-256 values against the original `final_test_config.json`. At an earlier point, the two dataset files were present locally but ignored by Git, while the split was tracked. The repository discussion therefore addressed making the exact inputs available to a clean checkout, subject to redistribution permission, rather than regenerating a different dataset or randomly resplitting the original molecules. The latest remote presence of every file still requires verification.

If the raw upstream file is absent, the documented verifier can download it:

```bash
python scripts/verify_reproducibility.py fetch-raw
```

It compares the downloaded bytes against `raw_pcsaft_sha256` and does not write the file if they differ. The upstream `main` branch may change. If this command reports a hash mismatch, recover the exact source revision used for the original calculation. Do not edit the saved digest to accept a new source silently.

The curated CSV is not a generic upstream file. Recreating it reliably requires the original curation rules, descriptor definitions and deterministic CSV serialization. It must either be available as the verified original artifact (where redistribution is permitted) or be regenerated by a verified exact build procedure. Likewise, preserve the original frozen split. A new random assignment is not a reproduction.

Cross-platform newline conversions can also alter byte-level SHA-256 values even if the CSV values look identical. Investigate such differences, record the original bytes, and consider explicit `.gitattributes` text policies for future archival commits. Do not weaken the provenance check just to obtain a PASS.

### 12.5 Safe preflight and independent rerun

After scientific imports and file checks pass:

```bash
python scripts/verify_reproducibility.py check --scope science
python src/final_holdout_evaluation.py --preflight
```

The preflight validates the frozen split and matches the 39 reference records without training. To recompute the completed experiment, use:

```bash
python scripts/verify_reproducibility.py recompute
```

On the original Windows environment, replace `python` with `.\.venv\Scripts\python.exe` if the virtual environment has not been activated. The verifier copies the three original inputs and evaluator into a separate temporary project structure, runs the evaluator's `--preflight` and `--run-final` modes there, and compares the state counts, molecule/temperature-fraction identity set, and the two aggregate property MAPEs. The default acceptance threshold is 0.5 percentage points for each aggregate MAPE, which allows a clearly specified numerical tolerance across environments; it is not an estimate of physical prediction uncertainty. The original run achieved displayed equality rather than merely falling within this tolerance.

The recorded output was:

```text
mean_pressure_ape_percent_on_comparable:
  recorded=20.544767%, rerun=20.544767%, difference=0.000000 percentage points
mean_density_ape_percent_on_comparable:
  recorded=2.663745%, rerun=2.663745%, difference=0.000000 percentage points
PASS: independent isolated rerun matches the original 39-molecule evaluation
Temporary computed outputs were discarded; the original frozen outputs are unchanged
```

This is directly observed evidence from the successful November submission-period terminal run. It verifies the two reported aggregate errors at the displayed six-decimal precision, the checked state counts and identifiers, and preservation of the original outputs. It is **not** a claim that every per-state value or every serialized model file was byte-identical; the verifier compares the specified aggregate and identity checks. A stronger Phase II verifier should compare all per-state reference/predicted pressures, densities, statuses and parameter predictions with justified numeric tolerances, as well as the aggregate scores.

To inspect newly computed outputs without overwriting existing results, choose an empty directory outside the main project:

```bash
python scripts/verify_reproducibility.py recompute --keep-dir ../es335-reproduction-output
```

Never remove the committed frozen CSVs merely to bypass the evaluator's overwrite safeguard. Repeating the exact final fit for independent verification is legitimate; tuning the model after viewing the final-test errors is not.

### 12.6 Check the public repository, not only the local computer

The relevant read-only Git commands are:

```bash
git fetch origin main
git ls-tree -r --name-only origin/main -- data/raw/esper2023.json data/processed/hydrocarbons_initial.csv results/predictions/molecule_split.csv REPRODUCIBILITY.md scripts/verify_reproducibility.py references/AI_USAGE.md
git status -sb
git diff -- src/integrate_ridge_feos.py
```

A file listed by `git ls-files` is tracked in the local index, which is not equivalent to being available on the latest remote branch. `git ls-tree` against the fetched remote branch checks what is actually committed there. The last observed Windows working tree contained an uncommitted modification to `src/integrate_ridge_feos.py`, among other modified and untracked development files. The diff was the hydrogen-safe reference-matching improvement described in Chapter 3. The final evaluator contains its own matching routine, so the successful isolated final rerun should not be used as evidence that the separate modified pilot script was included in or needed by that run.

### 12.7 Lessons from practical debugging

| Symptom encountered or anticipated | Underlying issue | Correct response |
|---|---|---|
| RDKit isolated-hydrogen warnings during reference scan | Default parsing/hydrogen removal on chemically out-of-scope records | Validate explicit hydrogen, fragment and element conditions before normalization; log rejected records |
| FeOs density calculation API mismatch | Differences between property access and method calls across code/library versions | Check the working environment and API; verify an actual density calculation, not merely syntax |
| Required dataset exists locally but not in GitHub | `.gitignore` excludes generated/raw data directories | Check remote tracking and arrange permitted distribution or deterministic exact regeneration |
| SHA-256 mismatch | Different file bytes, source revision, or serialization/newline conversion | Recover exact input; never change the recorded hash as a workaround |
| Verifier cannot be opened | Installer/copy path points to a ZIP or nonexistent extracted directory | Extract the package and check actual file paths before invoking the script |
| `--run-final` refuses to overwrite results | Intentional evaluation-integrity safeguard | Use isolated `recompute` mode |
| Git reports line-ending or blank-line warning | Windows text formatting, not scientific computation | Inspect staged diff; correct whitespace without altering frozen data bytes |
| Website reports data unavailable or HTTP 404 | Missing export JSON or wrong serving/deployment directory | Serve `docs/` using an HTTP server, confirm JSON path and browser network response |
| FAQ typography/layout differs from main site | Styling targeted a previous website theme or stylesheet | Use the actual Carbon container, font and theme tokens rather than unrelated CSS |

The major lesson is to distinguish scientific failure from software, packaging and deployment failure. A missing file does not prove the model is wrong; a good-looking website does not prove the calculations are reproducible. Diagnose the specific layer and retain evidence of the fix.

---

## 13. Interactive website and development history

### 13.1 Why an interactive website was built

ES335 required a working website that communicates the machine-learning reasoning and supports useful interaction. The site was designed as a research interface rather than merely a presentation of the two headline MAPE values. A reader should be able to investigate the evidence, compare configurations and inspect individual failures.

The website evolved from a static starter to a model-laboratory interface with descriptor comparisons, then to a Carbon-inspired visual system with light/dark themes and a methodology Q&A. The archived packages preserve those stages. The final published site is intended to be served from `docs/` by GitHub Pages; `docs-carbon/` and `docs-original/` are historical alternative sources rather than independent scientific experiments.

### 13.2 Data flow from scientific outputs to the browser

```mermaid
flowchart LR
    A[Saved CV and development results] --> E[Python export script]
    B[Frozen parameter metrics] --> E
    C[156 final VLE rows] --> E
    D[Dataset and split metadata] --> E
    E --> J[docs/data/results.json]
    J --> W[Static HTML CSS JavaScript]
    W --> X[Molecule explorer and scientific comparisons]
```

The Python exporter reads saved CSVs and configuration data. The archived model-laboratory exporter validates expected molecules and states, converts numerical fields into JSON, includes parameter and development model comparisons, and prepares data needed for plots. The browser reads `data/results.json` and constructs interactive visualizations. It does not rerun the learning process or call FeOs. The website therefore demonstrates already evaluated results; it is not a general arbitrary-SMILES prediction server.

The distinction matters for reproduction. To serve a previously generated site, a valid `docs/data/results.json` and the associated HTML/CSS/JavaScript files are sufficient. To regenerate that JSON, the exporter needs additional scientific artifacts including richer-feature data, enhanced and richer CV metrics, overfitting-check metrics, final parameter and VLE summaries, the split and configuration. It may optionally include development-pressure, density and sensitivity results. Regenerating the website is a separate workflow from rerunning the final evaluator.

### 13.3 Scientific interactions

The archived final-style interface supports or was designed to support these useful interactions:

| Interaction | Scientific purpose |
|---|---|
| Select a held-out molecule | Examine a single unseen structure's predicted/reference parameters and properties |
| Switch between pressure and saturated-liquid density | Observe that the same parameter predictions can have very different relative effects on two properties |
| Compare the four temperature points | Inspect the property curves, not only a single average error |
| Search and sort the 39-molecule error table | Find difficult cases and inspect outliers such as cycloheptane |
| Download one molecule's results | Enable independent examination of the displayed values |
| Change target, feature count or model in the model laboratory | Investigate how descriptor richness and algorithm choice affect parameter MAE/RMSE |
| View descriptor collisions and dataset distributions | Understand the information lost by a coarse representation and the chemical scope |
| Compare downstream development pressure/density results | Understand why model selection was based on the intended physical property |
| Read expandable methodology Q&A | Connect visual evidence to the decisions about PCA, scaling, model choice, data splitting and limitations |

The design uses IBM Plex Sans, rectangular components, CSS variables for light/dark themes, and accessible semantic controls. The early FAQ styling was initially written for an older site structure; a repair targeted the actual Carbon stylesheet and layout container. These are UI engineering details, not changes to the physical calculation or the saved test results.

### 13.4 Preview and rebuild the site

After checking the required files in a suitable environment:

```bash
python scripts/verify_reproducibility.py check --scope site
python -m http.server 8000 --directory docs
```

Open `http://127.0.0.1:8000/` in a browser, test a molecule selector, pressure/density switching, error sorting and filtering, and both themes. If the JSON is missing, verify the exporter inputs and then use:

```bash
python scripts/verify_reproducibility.py check --scope exporter
python src/export_website_data.py
```

The exporter regenerates presentation data from saved experiments, not new test predictions. Check scientific values after an export, since timestamps or harmless JSON formatting differences can change even when the numerical results remain the same. The website should state the reference-based interpretation of the errors everywhere they are shown. The live site could not be independently loaded during this retrospective; these descriptions follow the archived implementation rather than claiming a new production acceptance test.

---

## 14. Limitations, claims, and research integrity

### 14.1 What Phase I demonstrates

Phase I establishes that a structure-derived, regularized parameter regression model can be integrated with a molecular EOS and evaluated on unseen molecules within a restricted chemical domain. The experiments demonstrate that descriptor richness and model family affect intermediate parameter estimation, and that a configuration selected by downstream VLE behavior can differ from the configuration suggested by parameter MAE alone. The final frozen evaluation gives a finite, reproducible benchmark under the specified reference protocol.

### 14.2 What Phase I does not establish

| Limitation | Consequence |
|---|---|
| Reference labels and property curves come from published-parameter PC-SAFT | No independent experimental VLE accuracy claim |
| Only 194 saturated C3–C20 nonassociating hydrocarbons | Cannot assume validity for unsaturated, aromatic, polar, associating, ionic or much larger molecules |
| Random molecule-wise split rather than chemical-family holdout | Possible similarity between training and test molecules; no proven extrapolation performance |
| 39 distinct test molecules | Aggregate errors may be sensitive to a few difficult structures; uncertainty intervals were not established in the reviewed final results |
| Four temperatures tied to reference critical temperature | Not a fully independent arbitrary-structure/absolute-temperature inference workflow |
| Three independent regressors and raw parameter squared-error objectives | Does not explicitly model joint parameter covariance or optimize thermodynamic output loss |
| Fixed Ridge regularization and predefined feature sets | No evidence that all hyperparameters or descriptor subsets were exhaustively optimized |
| Ridge can predict nonpositive parameters | No structural positivity guarantee; the evaluator detects failures rather than enforcing constraints during training |
| Property baseline is a published-parameter reference; dummy baseline is scored on parameters | No demonstrated held-out direct-property or dummy-EOS benchmark in the recorded final evaluator |
| Local pressure sensitivity on selected development molecules | Does not establish global sensitivities, uncertainty, or the sole causal explanation for the ranking |
| No systematic wall-clock comparison against experimental parameter fitting | No demonstrated computational-speed or cost saving |
| Static website | No live arbitrary-SMILES inference or browser-side thermodynamic solver |
| Reproduction confirmed in the original Windows environment | Cross-platform and clean-clone scientific recomputation remain to be established independently |

### 14.3 Why honest negative results improve this project

The segment-diameter RMSE comparison and cycloheptane pressure outlier are useful evidence, not inconvenient facts to remove. A physically meaningful ML experiment should reveal its failure modes. Reporting all valid states, keeping solver failure statuses, and admitting that the strongest parameter-prediction model was not the strongest downstream model make the result more useful for the next phase.

An educational project is judged on the reasoning connecting the question, data, assumptions, validation and conclusions. A modest property error can still support a valuable scientific conclusion if the experiment is controlled and the claims are precise. Conversely, a visually impressive dashboard and a small reported error would be weak evidence if the split or data provenance were unclear.

### 14.4 AI assistance and attribution

AI tools, including ChatGPT, were used as supporting tools during selected project tasks, such as methodological discussion, debugging, reviewing results, website development and documentation. The numerical results derive from executed scientific Python scripts and saved outputs. AI-generated suggestions are not substitutes for checking the code, understanding the equations and reviewing evidence. The project author's disclosure is maintained in [references/AI_USAGE.md](references/AI_USAGE.md); descriptions of AI involvement should reflect the actual work performed and not exaggerate or conceal it.

FeOs, RDKit, scikit-learn, the original PC-SAFT research, the Esper2023 data publication and any other external code/data used should receive appropriate attribution. This document is a new retrospective explanation, not the original source publication or a claim to authorship of the EOS implementation. Source licensing and redistribution permissions should be verified before copying third-party data into a public archive.

---

## 15. Phase II research roadmap

### 15.1 Preserve Phase I before improving it

Phase II should start with a stable scientific benchmark, not overwrite the history of Phase I. Before making new modeling decisions, identify the exact Phase I Git commit, verify the availability of inputs and outputs, run the isolated verifier from a clean checkout, and archive the results and dependency information. If the repository maintainer chooses to create a Phase I release or Git tag, it should point to a reviewed, tested commit rather than an arbitrary working-tree state.

Keep the original 194-molecule dataset, frozen split, configuration and final results unchanged. Because the original 39 final-test results have already been observed, those molecules are now part of the known historical benchmark. They cannot serve as a repeatedly consulted untouched test set for successive model-selection decisions. A Phase II confirmatory evaluation needs a fresh held-out population, an independent experimental dataset, or another genuinely predeclared evaluation strategy. Reusing the old test for a purely descriptive comparison can be acceptable if it is clearly labeled as previously seen and not presented as new independent evidence.

### 15.2 Define the Phase II objective before selecting an algorithm

The Phase I result suggests that the highest-value improvement is not simply increasing descriptor count. The key open question is:

> Can a better structure-to-parameter representation and a property-aware learning objective improve the fidelity and robustness of VLE predictions, while maintaining independent evaluation and interpretable physical constraints?

A Phase II research plan should specify whether the primary target is saturation pressure, a joint pressure/density objective, parameter fidelity, extrapolation, or experimental property accuracy. Each has a different appropriate loss and validation strategy. For example, optimizing only raw parameter RMSE may improve fitted labels while worsening pressure, precisely the mismatch discovered in Phase I.

### 15.3 Recommended work packages, in order

| Work package | Proposed experiment | Evidence needed for success |
|---|---|---|
| WP0: Archive and reproducibility | Verify a clean checkout, exact data hashes, dependency installation and state-level recomputation; preserve Phase I revision | Reproduction log with Git commit, environment, inputs and complete output comparisons |
| WP1: Data quality and error analysis | Inspect the original curation, target distributions, structural groups, duplicate fits and descriptor collisions | Deterministic data audit and documented exclusion/duplicate decisions |
| WP2: Evaluation protocol | Establish family/size-aware development splits and a fresh confirmatory test before model research | Versioned split manifests, predeclared metrics and no test-driven tuning |
| WP3: Representation ablation | Compare 5/12/28 descriptors, fingerprint types and lengths, feature selection and PCA under identical model settings | Repeated development CV and same-state VLE results with clear ablation tables |
| WP4: Model and loss improvement | Evaluate regularization, constrained positive targets, multioutput methods and property-aware loss | Improved development performance with all failures retained and a justified selection rule |
| WP5: Uncertainty and robustness | Molecule-level bootstrap, group-wise errors, learning curves, solver success and uncertainty calibration | Confidence intervals, applicability-domain indicators and failure analysis |
| WP6: Chemical expansion | Review and add compatible source molecules under an explicit new scope | Audited labels, consistent EOS schemas and independent chemical-family tests |
| WP7: Experimental validation | Compare against traceable experimental saturation-pressure/density data at specified absolute temperatures | Evidence that distinguishes experimental agreement from reproduction of fitted reference EOS |
| WP8: Deployment | Optional new-molecule inference, validation of structural input and temperature, explicit uncertainty and domain warnings | Reproducible backend or local tool; no unsupported live-model claims |

### 15.4 Better model-selection experiments

A controlled ablation changes one factor at a time. For instance, use the same Ridge algorithm, same regularization search and same folds with 5, 12, 28 and 156 features. Next compare tree models with the same feature sets. Then vary fingerprint radius/length, count versus bit encoding, or chirality flags. The effects of model family and representation can be separated much more convincingly than by comparing Ridge-5 directly with Extra-Trees-156.

Evaluate PCA as a candidate preprocessing step rather than an assumed improvement. Fit scaling and PCA on the training portion of each fold; select the number of components only within the development protocol. Test whether retained components improve the *property* objective, not merely whether they explain a large fraction of feature variance. Consider alternative feature-selection approaches that preserve interpretability and compare them to the predefined Phase I descriptors.

A small grid over Ridge regularization, tree depth/leaf size and ensemble settings is more defensible on this dataset than launching a large neural-network search without sufficient data or a nested evaluation strategy. Learning curves and repeated cross-validation can indicate whether model complexity is limited primarily by sample size. Chemical-family or carbon-number-group holdouts can test how well different models extrapolate beyond closely related training molecules.

### 15.5 Physically aware parameterization and objectives

The raw targets are positive. Instead of predicting a parameter directly and detecting invalid outputs afterward, a possible candidate predicts its logarithm and transforms it back:

$$
\widehat\theta_j=\exp(g_j(x)).
$$

This enforces positivity but does not guarantee all parameter combinations are physically plausible or solver-stable. It changes the statistical objective and must be evaluated fairly.

A second candidate is multioutput prediction that models dependencies among $m$, $\sigma$ and $\epsilon/k_B$. The most ambitious extension is a property-aware objective combining parameter and thermodynamic errors. For example, a **proposed**, not implemented, development loss could be

$$
\mathcal{L}=
\lambda_\theta\mathcal{L}_{\mathrm{parameter}}
+\lambda_P\mathcal{L}_{\log P}
+\lambda_\rho\mathcal{L}_{\rho}
+\lambda_f\mathcal{L}_{\mathrm{failure}}.
$$

Each term needs a dimensionally sensible definition, and weights must be selected before confirmatory evaluation. Pressure log ratios are attractive for spanning a wide pressure range. The density term could use normalized relative error. A failure term would need a justified handling of invalid parameters and failed EOS solves; it must not simply remove difficult observations from the objective.

End-to-end training through an equilibrium solver is technically more demanding than the Phase I sequential workflow. FeOs provides thermodynamic derivatives internally, but that alone does not establish an automatic differentiable training path through a Python ML framework. Potential routes include sensitivity-weighted losses, differentiable surrogate functions validated against FeOs, or optimization methods with explicit gradient/solver treatment. Establish the feasibility and correctness of the gradient pathway before claiming physics-informed end-to-end optimization.

### 15.6 Dataset expansion without changing the old scientific question silently

The earlier audit identifies 21 larger saturated candidates and 212 unsaturated/aromatic candidates. A sensible first expansion would evaluate the size regime separately rather than immediately adding every new structure. Review exact parameter records, source fit quality, duplicate identities and physical compatibility. Adding aromatic or unsaturated chemistry should be an explicitly broadened target domain. Adding molecules requiring polar or association terms is a larger modeling change because the parameter vector and EOS terms may differ.

A larger dataset is beneficial only if its labels are consistent and its validation protocol reflects the new intended use. Combining incompatible fitted targets or repeatedly moving difficult molecules out of the test set can make numerical scores look better while making the scientific question less meaningful.

### 15.7 Independent experimental benchmarking

The most important scientific improvement would be to obtain independent, traceable experimental vapor-pressure and liquid-density measurements at specified temperatures. Harmonize molecule identities and units, distinguish saturated-liquid measurements from general compressed-liquid measurements, and check whether the experimental observations overlap the data used to fit the published parameters. An external dataset that overlaps the source fitting data is not necessarily an independent measurement benchmark for the underlying reference EOS.

Evaluate at common absolute temperatures supplied independently of the reference critical point. Report the performance of both the published-parameter PC-SAFT model and the ML-assisted version against the experimental values; this will distinguish inherited EOS/reference error from the additional parameter-estimation error. Preserve measurement conditions, uncertainty where available, the source publication and any data access/license restrictions.

### 15.8 Uncertainty and reporting recommendations

Report per-molecule errors, median and tail percentiles, signed bias, property-specific errors and solver coverage. Use molecule-level bootstrap resampling or another justified grouped inference procedure; do not count four states of the same molecule as four independent chemical examples. Investigate errors across carbon counts, branching, ring topology and distance to training structures. A prediction for a molecule far outside the training chemical domain should carry an applicability-domain warning rather than an unjustified confidence claim.

A Phase II model should be selected with development evidence under a predeclared rule. A legitimate improvement would be lower relevant property errors at comparable or better solver coverage, together with valid uncertainty analysis and independent confirmatory evaluation. No particular numerical improvement threshold has been established by Phase I; set it as part of the new research protocol rather than inventing a promised future score.

---

## 16. Technical defense and questions

This chapter provides a reader with a concise way to test their understanding. The answers are deliberately bounded by what the project actually did. For questions requiring exact unreported numbers, consult the saved artifacts rather than invent an answer.

### 16.1 Problem and thermodynamics

**Q1. What is the project in one minute?**  
Phase I learns three fitted PC-SAFT molecular parameters from RDKit descriptors for saturated C3–C20 hydrocarbons. It then passes the predicted parameters to FeOs to calculate pure-component saturation pressure and saturated-liquid density. The final model was selected using development VLE error, refitted on 155 molecules and evaluated on 39 held-out structures at four reference-defined temperatures each. The primary property errors were 20.544767% and 2.663745% relative to published-parameter PC-SAFT, respectively.

**Q2. Why PC-SAFT instead of a direct vapor-pressure regressor?**  
The project was motivated by learning molecule-specific physical parameters. The parameter triplet is reusable at different temperatures and FeOs solves the EOS equilibrium conditions. A direct property model is an alternative that could be benchmarked later, not an inferior approach proven by this study.

**Q3. What do the three parameters mean?**  
$m$ is the dimensionless effective segment number, $\sigma$ is the effective segment diameter in angstroms, and $\epsilon/k_B$ is the dispersion-energy scale expressed in kelvin. They are coupled fitted quantities; $m$ is not an integer atom count, and none should be mistaken for a directly observed isolated molecular property.

**Q4. What is pure-component VLE?**  
The liquid and vapor phases of one chemical substance coexist at the same temperature and pressure with equal chemical potential (or fugacity). The solver calculates saturation pressure and the liquid/vapor states satisfying these conditions.

**Q5. Why did we use FeOs? Did we implement PC-SAFT ourselves?**  
FeOs is a documented EOS framework providing critical-point and phase-equilibrium calculations. We implemented the molecular data, ML, reference matching and evaluation around it; we did not reimplement or train the core PC-SAFT equation.

**Q6. Why choose those four temperatures?**  
The fractions 0.65, 0.70, 0.75 and 0.80 of each reference critical temperature provide a common reduced-temperature protocol within the subcritical region. The reference and predicted EOS use the same absolute temperatures. The limitation is that a reference $T_c$ is needed to set the benchmark grid.

**Q7. What is the difference between a fitted parameter and an experimental observation?**  
The source parameter is the outcome of an EOS regression against thermodynamic data. The Phase I reference pressure or density is subsequently calculated by that EOS with those fitted values. It is not a new laboratory observation.

### 16.2 Data and representations

**Q8. Why use Esper2023?**  
It is a large, published parameter collection distributed in a machine-readable format compatible with FeOs. Its identifiers and parameter records support molecular descriptor extraction and consistent reference EOS construction.

**Q9. Why only 194 of 1,842 records?**  
The initial study deliberately restricts the chemical domain and EOS schema. It excludes additional polar/association terms and inappropriate chemistry, retains saturated neutral connected C/H-only molecules with 3–20 carbons, and preserves unique valid structures. The later expansion audit identified 233 additional candidates outside that original scope; those were not automatically included.

**Q10. Why exclude alcohols or water even though PC-SAFT can model them?**  
They may require association and other additional interaction parameters. A three-output regressor cannot represent all their necessary EOS terms. The restriction ensures that the studied parameterization is consistent across the selected molecules.

**Q11. What does one training row represent?**  
One unique canonical molecular structure with published parameter labels and structure-derived numerical descriptors, not one temperature or one raw experimental data point.

**Q12. How do we prevent duplicates?**  
Use canonical molecular identity, inspect multiple source parameter records, and validate that curated/split tables contain unique matching SMILES. The final evaluator checks exact set equality and one-to-one joins. Canonicalization does not imply merging chemically distinct isomers.

**Q13. Which features are used by the final model?**  
`molecular_weight`, `carbon_count`, `ring_count`, `rotatable_bonds`, and `branch_points`. The exact initial descriptor definitions should be checked in the original builder; the frozen table contains the values used by the model.

**Q14. What is a descriptor collision?**  
Two or more different molecules share the same chosen numeric feature vector. A deterministic model cannot distinguish them from those inputs. The original five descriptors had 77 training molecules in collision groups and 106 distinct vectors; the 156-feature representation reduced those figures to three collision-group members and 153 distinct vectors.

**Q15. What is a Morgan fingerprint?**  
A fixed-length encoding of local atomic graph neighborhoods. Phase I used a radius-2, 128-bit, chirality-aware binary fingerprint appended to 28 descriptors. Bits can collide, so the representation is not guaranteed to identify every molecule uniquely.

**Q16. Did we use PCA?**  
Not in the selected final pipeline. We compared predefined sets of original descriptors and fingerprints. PCA would create new linear combinations of inputs, selected by feature variance, and is a candidate for future controlled experiments.

### 16.3 Machine learning and model choice

**Q17. Did we standardize the data?**  
Yes, the Ridge pipelines use `StandardScaler`. The final and downstream Ridge configurations also use median feature imputation. The transformations are fitted only on the appropriate training data. The richer parameter CV pipeline uses scaling without imputation and checks that its inputs are finite. Trees use threshold-based splits and generally do not require feature scaling.

**Q18. Why use Ridge instead of ordinary linear regression?**  
The $L_2$ coefficient penalty stabilizes a linear fit when features are correlated or numerous relative to the available data. Molecular size descriptors are correlated, and the dataset is small. The fixed $\alpha=1$ is a recorded candidate setting, not a universally optimal value.

**Q19. What is the baseline?**  
A mean-prediction `DummyRegressor` for each target, fitted only on the training pool. It provides the parameter-prediction reference without using molecular information. It was not propagated through the EOS in the archived final evaluator.

**Q20. Why test Random Forest and Extra Trees?**  
They capture nonlinear relationships and feature interactions. They offer a meaningful contrast to a regularized linear model and can exploit richer structural representations. The recorded ensembles use 200 estimators and minimum leaf size two, with seed 42.

**Q21. Why does Extra Trees-156 have higher pressure error?**  
It improved parameter MAE in training-only CV, but PC-SAFT pressure depends nonlinearly on the three predicted parameters together. Joint errors, local sensitivities, representation effects and statistical generalization are plausible mechanisms. The data establish the downstream ranking, not a uniquely proven cause of that ranking.

**Q22. Why did we restrict the final model to five features? Couldn't more features help?**  
More features could help in another controlled experiment. Among the three shortlisted development VLE configurations, Ridge-5 had the lowest observed pressure MAPE (16.2203% versus 17.9553% for Ridge-12 and 25.9094% for Extra-Trees-156). That was the selection rule. Five is not theoretically optimal, and the three-way comparison does not isolate feature count from model family.

**Q23. How can a feature representation have fewer collisions yet worse validation performance?**  
Discriminating identities increases the available information, but the model still has to learn a relationship that generalizes. Extra features may be redundant, rare, or weakly relevant; a small dataset may be insufficient to estimate a flexible relationship. Additionally, parameter error and downstream thermodynamic error are different objectives.

**Q24. Are we training one model or three?**  
The final code trains three independent Ridge pipelines, one for each PC-SAFT target. They share the feature list and training molecule set. It does not learn a coupled three-parameter thermodynamic loss.

### 16.4 Validation and results

**Q25. Why split into 155 and 39?**  
The original seeded 80/20 molecule-wise holdout provides a development pool and a reserved assessment population. The code validates the saved split against the sorted-identity split with seed 42. The 155-molecule pool is used for CV and the development VLE split; the 39 final molecules are reserved for the frozen assessment.

**Q26. Why are there two different 39-molecule sets?**  
One is the development-validation subset inside the 155-molecule pool, obtained with seed 17 and accompanied by 116 development-fitting molecules. The other is the outer final holdout. They must never be confused. The final model is refitted on all 155 after choosing its specification.

**Q27. Why did we start with 12 development molecules?**  
To verify that the full descriptor-to-Ridge-to-FeOs workflow worked before expanding the more expensive downstream comparison. The pilot yielded 48 successful pressure pairs. The full model comparison then used all 39 development-validation molecules.

**Q28. What is MAE, RMSE and MAPE?**  
MAE is the mean absolute prediction residual in the target's units. RMSE is the square root of mean squared residuals and emphasizes large errors. MAPE averages absolute relative errors times 100. The project uses parameter MAE/RMSE and downstream pressure/density MAPE, with reference quantities explicitly identified.

**Q29. What are the headline results and what are they relative to?**  
The frozen test pressure MAPE is 20.544767%, liquid-density MAPE is 2.663745%, and all 156 attempted pairs are comparable. The reference is FeOs/PC-SAFT with published fitted parameters, not independent experimental measurements.

**Q30. Does 100% convergence mean 100% accuracy?**  
No. It means all evaluated states returned valid values under the solver and numerical checks. The predictions can still differ substantially from the reference.

**Q31. Are the 156 final points independent samples?**  
No. They are four temperature states for each of 39 distinct held-out molecules. Multiple states share one predicted parameter triplet. Use molecule-level rather than independent state-level inference when constructing uncertainty estimates.

**Q32. Did Ridge beat the baseline on everything?**  
No. The public report explicitly notes that Ridge's final $\sigma$ RMSE is slightly worse than the mean baseline. The exact parameter-metric table is the proper source for complete comparisons. This limitation is retained rather than hidden.

**Q33. Why was pressure harder to predict than density?**  
The observed relative pressure errors are larger. Property-specific nonlinear sensitivities, attraction/packing balance and joint parameter errors can explain such differences. The local pressure-sensitivity investigation supports the importance of propagation, but does not prove a universal explanation for all molecules or conditions.

**Q34. What happened when predicted parameters or phase-equilibrium calculations failed?**  
The evaluator checks finite positive parameters and property values, records setup/solver statuses and retains the attempted rows. It does not silently clip predictions or invent values. It calculates error on comparable states and reports failure counts; in the final assessment all states were comparable.

**Q35. What is the pressure sensitivity calculation?**  
For each selected development molecule at $0.75T_{c,\mathrm{ref}}$, perturb one parameter by ±1%, keep temperature and other parameters fixed, compute both pressures, and estimate $\partial\ln P/\partial\ln\theta$. Combine signed sensitivities with log parameter ratios to approximate pressure-error contributions and inspect the linearization residual.

### 16.5 Reproducibility, limits, and future work

**Q36. What did the successful reproducibility test establish?**  
The three original scientific input hashes matched the frozen configuration. In the original Windows environment an isolated rerun reproduced both aggregate final property MAPEs to six displayed decimals, with the expected state counts and identity set and without overwriting the stored results. It did not establish a clean-clone, raw-data reconstruction, or cross-OS success by itself.

**Q37. Why hash the inputs and save the split?**  
The hash identifies the exact bytes used for the scientific calculation, and the saved split identifies the exact chemical populations. Without them, a superficially similar dataset or a new random split could change the results and invalidate comparison.

**Q38. Does the website perform live PC-SAFT calculations?**  
No. It displays saved experiments exported to JSON. The interactive controls select and visualize recorded evidence. Arbitrary-molecule inference would require additional descriptor construction, model execution, EOS construction and failure/domain handling.

**Q39. Is this a physics-informed neural network?**  
No. It is a sequential ML-assisted EOS workflow. The physics is used after parameter prediction and as a development evaluation criterion. The models were trained on parameter labels, not an end-to-end differentiated thermodynamic residual.

**Q40. How should Phase II improve the project?**  
First preserve and verify Phase I. Establish a fresh independent evaluation protocol, improve representations through controlled ablations, explore positive or coupled parameter prediction and thermodynamically relevant losses, quantify uncertainty, expand chemistry carefully, and ultimately compare with independent experimental properties. Do not choose new models by repeatedly optimizing the already observed Phase I final set.

---

## 17. Glossary

| Term | Meaning in this project |
|---|---|
| EOS | Equation of state; mathematical relationship governing thermodynamic properties |
| PC-SAFT | Perturbed-Chain Statistical Associating Fluid Theory, the molecular EOS used in the property calculations |
| PCP-SAFT | Polar extension of PC-SAFT; the upstream parameter collection includes records with additional interaction terms |
| VLE | Vapor–liquid equilibrium |
| $T_c$ | Critical temperature; `reference_Tc_K` is the published-parameter EOS critical temperature in kelvin |
| Saturation pressure | Equilibrium pressure of a pure component's coexisting liquid and vapor at a specified temperature |
| Saturated-liquid density | Mass density of the liquid coexistence phase, expressed in kg/m³ |
| SMILES | Text encoding of a molecular structure; used to construct a molecular graph and identify structures |
| Canonical SMILES | A consistently generated structural string under a specified implementation; used as the join/split key |
| Descriptor | Numerical summary of a molecule's graph or structure-derived physicochemical properties |
| Morgan fingerprint | Circular atomic-neighborhood representation encoded as a fixed-length bit vector in Phase I |
| Descriptor collision | Different molecular identities with identical selected feature vectors |
| Feature engineering | Construction of numerical representations from structural inputs |
| PCA | Principal component analysis; projects features onto covariance-based directions |
| Standardization | Centering and scaling features with training statistics |
| Imputation | Replacement of missing feature values using a learned or specified rule |
| Ridge | Linear regression with $L_2$ coefficient regularization |
| Ensemble | A predictor combining multiple models, such as multiple randomized regression trees |
| Baseline | A simple comparison method; here, training-mean parameter prediction |
| CV | Cross-validation; repeated training/validation partitions within the development data |
| Frozen holdout | Reserved set and fixed assessment procedure, not reused for model selection |
| Data leakage | Improper use of evaluation or unavailable prediction-time information when fitting or selecting a model |
| MAE / RMSE | Absolute and squared-error-based regression metrics in the target units |
| APE / MAPE | Absolute percentage error and its mean over the scored observations |
| Convergence | Successful numerical solution according to the solver/evaluator's validity checks, not an accuracy guarantee |
| Sensitivity | Local derivative of a property with respect to a parameter; here, a logarithmic pressure derivative |
| SHA-256 | A digest of the input bytes used to verify provenance and detect changes |
| Reproducibility | Ability to recreate specified results under a documented code, data and environment protocol |
| Applicability domain | The chemical/thermodynamic region in which a model has supporting evaluation evidence |

---

## 18. References and evidence register

### 18.1 Scientific and software references

1. Gross, J.; Sadowski, G. **Perturbed-Chain SAFT: An Equation of State Based on a Perturbation Theory for Chain Molecules.** *Industrial & Engineering Chemistry Research* **2001**, 40(4), 1244–1260. [DOI: 10.1021/ie0003887](https://doi.org/10.1021/ie0003887). Original molecular EOS foundation.
2. Esper, T.; Bauer, G.; Rehner, P. **PCP-SAFT Parameters of Pure Substances Using Large Experimental Databases.** *Industrial & Engineering Chemistry Research* **2023**, 62(37), 15300–15310. [DOI: 10.1021/acs.iecr.3c02255](https://doi.org/10.1021/acs.iecr.3c02255). Source parameter publication. The distributed JSON is listed in the [FeOs PC-SAFT parameter directory](https://github.com/feos-org/feos/tree/main/parameters/pcsaft). The exact historical JSON used in Phase I is identified by the frozen SHA-256 value, not by the current `main` branch alone.
3. Rehner, P.; Bauer, G.; Gross, J. **FeOs: An Open-Source Framework for Equations of State and Classical Density Functional Theory.** *Industrial & Engineering Chemistry Research* **2023**, 62. [DOI: 10.1021/acs.iecr.2c04561](https://doi.org/10.1021/acs.iecr.2c04561). [Source](https://github.com/feos-org/feos) and [documentation](https://feos-org.github.io/feos/). EOS software framework used for reference and predicted phase equilibrium. Check version-specific documentation for the installed release.
4. RDKit, **Open-source cheminformatics software**. [Project and documentation](https://www.rdkit.org/) · [Python getting-started guide](https://rdkit.org/docs/GettingStartedInPython.html) · [Fingerprint-generator API](https://www.rdkit.org/docs/source/rdkit.Chem.rdFingerprintGenerator.html). Molecular graph parsing, descriptors, and Morgan fingerprint generation.
5. Rogers, D.; Hahn, M. **Extended-Connectivity Fingerprints.** *Journal of Chemical Information and Modeling* **2010**, 50(5), 742–754. [DOI: 10.1021/ci100050t](https://doi.org/10.1021/ci100050t). Background on circular structural fingerprint representations; the implementation used in this project is RDKit's specified Morgan generator.
6. Scikit-learn, **User Guide and API reference**: [Ridge regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html), [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html), [ExtraTreesRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html), [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html), and [common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html). Model and validation background; exact Phase I behavior depends on the recorded installed version.
7. NumPy ([documentation](https://numpy.org/doc/)), pandas ([documentation](https://pandas.pydata.org/docs/)), Matplotlib ([documentation](https://matplotlib.org/stable/)), joblib ([documentation](https://joblib.readthedocs.io/)), and si-units ([package distribution](https://pypi.org/project/si-units/)). Supporting computational stack.
8. [NIST PC-SAFT EOS technical note](https://trc.nist.gov/TDE/TDE_Help/eos-PC-SAFT.htm). Additional EOS parameter and formulation background.
9. [Astral uv documentation](https://docs.astral.sh/uv/) and [GitHub Pages documentation](https://docs.github.com/en/pages). Tools for cross-platform environment instructions and the static research site, respectively.
10. [Phase I source repository](https://github.com/naivvaghela-nv/es335-ml-pcsaft) and [research website](https://naivvaghela-nv.github.io/es335-ml-pcsaft/). The public repository root/README was accessible on 30 November 2026; direct retrieval of the website and individual source files was not successful during this document preparation.

The references above give technical background and upstream attribution; they are not claims that every listed source was read during the original October planning stage. The project history relies on the primary records below.

### 18.2 Evidence register for the historical record

| Evidence reviewed | What it establishes | Boundary of the evidence |
|---|---|---|
| Original project conversation/planning notes and October proposal/registration record | Professor's molecular-EOS suggestion, alternatives considered, ES335 scope and proposed toolchain | Early ideas are not evidence that all proposed methods were implemented |
| Dated `ml_findings_for_final_report.md`, 2 November 2026 | Descriptor collisions, parameter CV results, expansion counts and initial integration milestone | Development-stage note predates the final test; exact underlying metric CSVs should be consulted for full tables |
| Recorded 1 November terminal output from `development_model_vle_curves.csv` and `development_model_vle_comparison.csv` | Exact pilot model comparison values and cyclopropane worked example | 12-molecule development sample, not the final test |
| Archived `build_richer_features.py`, `compare_richer_models.py`, `audit_expansion_candidates.py` | Exact descriptor lists, fingerprint settings, CV estimators/seeds, validation and audit logic | Does not provide the entire original curation implementation or a new executed result |
| Archived `integrate_ridge_feos.py`, `fix_feos_hydrogen_warning.py`, `compare_development_vle_models.py` | Initial integration, reference lookup, hydrogen-safe fix, pilot selection, EOS and comparison methods | Current committed revision and full `all39` source require separate inspection |
| Archived `evaluate_development_density.py` and `analyze_pcsaft_sensitivity.py` | Development-density and local sensitivity methods, inputs and intended outputs | Full saved numerical density/sensitivity rows were unavailable in this review |
| Archived `final_holdout_evaluation.py` | Exact final model and feature specification, model-selection values, input validation, FeOs calls, failure handling, saved artifacts and frozen protocol | Does not independently prove successful execution; terminal evidence below establishes it |
| Submission-period terminal evidence of SHA-256 checks and isolated recompute PASS | Three original input hashes matched; both final aggregate property errors reproduced at displayed precision with matching checked counts and state identities | Original local Windows environment; not proof of clean install on all operating systems or state-by-state byte identity |
| Archived website starter/model-laboratory/Carbon/FAQ packages | Frontend evolution, export architecture, intended interactions, theme repair | Latest production deployment not independently loaded during this review |
| Archived `REPRODUCIBILITY.md` and verifier implementation | Audit, cross-platform setup, source recovery and safe recomputation contract | Proposed cross-platform setup is not itself a passed clean-machine test |
| Public README and repository-root listing accessed on 30 November 2026 | Current public project framing, root guide/requirements paths, scientific summary, rendered AI-disclosure link | Individual files and full clone were unavailable in this review; no official grade or portal submission result established |

### 18.3 Where to look before answering questions requiring additional exact values

Some historical details were not recoverable from the reviewed materials. A maintainer should use the following sources before extending the report with new exact claims:

| Missing or incomplete detail | Authoritative artifact to inspect |
|---|---|
| First-generation curation and descriptor formulas, duplicate-record choice, exact filtering counts | Original curation scripts/notebooks, raw JSON, and frozen curated CSV |
| Complete five-/twelve-feature CV results and train/validation overfitting metrics | `results/metrics/enhanced_descriptor_cv.csv`, `development_overfitting_check.csv` |
| Complete full-development pressure and density metrics | `development_model_vle_comparison_all39.csv`, `development_density_summary_all39.csv` |
| Exact numerical signed sensitivities and residuals | `development_pressure_sensitivities.csv`, `development_pressure_error_decomposition.csv` |
| All final parameter metrics, exact outlier values, state-wise errors and medians | `final_test_parameter_metrics.csv`, `final_test_per_molecule.csv`, `final_test_vle_curves.csv`, `final_test_thermo_summary.csv` |
| Exact package versions, original data hashes and commit provenance | Requirements files, environment transcript, `final_test_config.json`, Git history |
| Complete chronological implementation history | `PROJECT_LOG.md`, Git commit history and the archived development artifacts |
| Latest repository inclusion and cross-platform reproducibility | Clean-clone test logs, remote file inventory and actual OS-specific runs |

These are verification tasks, not hidden negative results. A reader can understand and defend the scientific method using the available evidence, while distinguishing it from numerical or historical details that require additional primary artifacts.

---

## Closing statement: the Phase I benchmark

The first phase began with a straightforward question about learning molecular EOS parameters. It became an investigation of the relationship between molecular representation, statistical prediction, and physical property fidelity. It established a restricted and traceable dataset, tested increasingly informative representations, demonstrated the full thermodynamic integration, and selected the final model according to a meaningful downstream objective. The fact that the compact Ridge configuration outperformed the shortlisted richer alternatives on development saturation pressure is the most important lesson, not a reason to stop exploring richer models.

The preserved Phase I benchmark is Ridge-5 on the original 155/39 molecule split, evaluated at four reference-defined temperatures per test molecule, with final pressure MAPE 20.544767%, density MAPE 2.663745%, and 156 comparable states for each property. The isolated rerun reproduced the reported aggregate metrics. Future work should make the evaluation broader, more independent, and more physically informative without rewriting this historical result.

**Phase I is the foundation; Phase II is a new research experiment.**
