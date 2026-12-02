# Expected Utility vs. Prospect Theory: Modeling Human Choices Under Risk
Comparing expected value, expected utility theory, and prospect theory as models of human behavior in decisions involving financial risk. 

### Research question: How well do different mathematical models predict human choices between risky options?


### Models: Expected value, expected utility, and prospect theory.

#### Expected utility theory (EUT):
- EUT was implemented based on three components:

1. $\alpha$ - the Arrow Pratt Risk Aversion parameter, which represents an individual's personal risk aversion. $\alpha$ is constant when calculated for the CARA Utility Formula.

2. Constant Absolute Risk Aversion (CARA) Utility Formula: this power utiltiy function was chosen as CRRA was not applicable to the CPC18 dataset; negative lottery outcomes could have led to complex-number expected utilities. Though complex numbers may be obviated by shifting CRRA using the individual's baseline wealth, initial wealth was not collected in the creation of the dataset. Thus, CARA was chosen for its robustness to negative outcomes and independency of baseline wealth. CARA was chosen under the assumption that the individuals were risk averse. This has yet to be validatd based on CPC18 data. 

CARA Utility Function:

$$ 
u_a(x) = \begin{cases}
(1-e^(-ax))/a \text{if} x \neq 0 \\
x \text{if} x \eq 0
\end{cases}
$$ 



3. EUT - this represents a unitless "average satisfaction" score that an individual would get from taking a gamble. 

a = relative risk aversion (Arrow-Pratt RA)

#### Prospect Theory

- Future extension: cumulative prospect theory 

#### Stochastic choice function (to represent variance in actual choice)

https://pmc.ncbi.nlm.nih.gov/articles/PMC9298769/?utm_source=chatgpt.com 

### Approach: Synthetic validation followed by empirical analysis of human choices.


### Tools: Python, NumPy, Pandas, SciPy, Matplotlib.


### Dataset:

#### Inclusion Criteria
- Trials before feedback
- Non-ambiguous (probabilities of both lotteries were known to participants)

#### Training Dataset: [Calibration Data for Choice Prediction Competition 2018 (CPC18)] (https://zenodo.org/records/845873#.WeDg9GhSw2x)

#### Testing Dataset: 

### References Reads:
- https://link.springer.com/article/10.1007/s11166-024-09443-5 