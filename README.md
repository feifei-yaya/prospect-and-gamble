<!-- $$\usepackage{amsmath}$$ -->

# Expected Utility vs. Prospect Theory: Modeling Human Choices Under Risk
Comparing expected value, expected utility theory, and prospect theory as models of human behavior in decisions involving financial risk. 

### Research question: How well do different mathematical models predict human choices between risky options?


### Models: Expected value, expected utility, and prospect theory.

### Project Structure
1. Monte-Carlo Simulation

I chose to include simulation in this project given its proven (yet sometimes overlooked) benefits to theory-building in psychology. This could bridge the gap between psychology theories and modern computational modeling. 
https://pubmed.ncbi.nlm.nih.gov/33482070/ 

Extension: drawing from normal distribttion to model heterogenous participants 

2. Justification for parameter recovery: https://pmc.ncbi.nlm.nih.gov/articles/PMC11335833/

Baseline simulation parameter values: 
https://www.jstor.org/stable/41755005?seq=15 

#### Expected utility theory (EUT):
- EUT was implemented based on a three-step Monte Carlo pipeline: 

1. $\alpha$ - equals the Arrow-Pratt coefficient of absolute Risk Aversion, which represents an individual's personal risk aversion. 

Arrow-Pratt:

$$
A(x) = 
$$

2. Constant Absolute Risk Aversion (CARA) Utility Formula: this power utiltiy function was chosen as CRRA was not applicable to the CPC18 dataset; negative lottery outcomes could have led to complex-number expected utilities. Though complex numbers may be obviated by shifting CRRA using the individual's baseline wealth, initial wealth was not collected in the creation of the dataset. Thus, CARA was chosen for its robustness to negative outcomes and independency of baseline wealth. CARA was chosen under the assumption that the individuals were risk averse. This has yet to be validatd based on CPC18 data. 

CARA Utility Function:

$$ 
u_a(x) = \begin{cases}
\frac{1-e^{-ax}}{a} & \text{if } x \neq 0 \\
x & \text{if } x = 0
\end{cases}
$$ 

$$ a < 0 \text{: risk seeking} \\ 
a = 0 \text{: risk neutral} \\
a > 0 \text{: risk averse}
$$

Because the $-ax$ exponent term must be unitless, the outcome $x$ was not normalized so the units of  $a$ would be consistent. Thus all $x$ are in shekels. 



3. EUT - this represents a unitless "average satisfaction" score that an individual would get from taking a gamble. 

a = relative risk aversion (Arrow-Pratt RA)

#### Cumulative Prospect Theory

- cumulative prospect theory transforms cumulative probabilities so that people only overweight extreme unlikely events rather than all unlikely events; improvement from just prospect theory 
- framing effect 

- non-strict complementary cumulative probabiltiy distribution for probability that the payoff is at least $x$:

$$
p^{(j)}_c = P(X \geq x_j) = \sum_{i=j}^{n}(p_i)
$$

Where $p_i$ is the probabilty of an outcome occuring and $p^{(c)}_j$ is the cumulative upper-tail probabilty used for the below probability weighting function. 

- Chosen probability weighting function (paramteric form prospoed by Kahneman and Tversky) 

$$
w(p_c) = \frac{p_c^{\gamma}}{[p_c^{\gamma}+(1-p_c)^{\gamma}]^{\frac{1}{\gamma}}}
$$

- Comparisons between existing weighting functions: https://pmc.ncbi.nlm.nih.gov/articles/PMC3895409/ 

- Value function used (Kahneman and Tversky, 1992): 

$$
v(x) = \begin{cases}
x^\alpha & \text{if } x \geq 0 \\ 
-\lambda(-x)^\beta & \text{if } x < 0
\end{cases}
$$

- $x$ represents the gain or loss associated with a lottery outcome 

- Note: Original weighting by Kahneman and Tversky in CPT paper chosen for modelign convenience (one variable controlling curve); other probability weighting functions might suit the population better 
- stochastic dominance 

$$

CPT(x) = \sum{x_i>0}

$$

- Interesting plug: the probability weighting function is nearly identical to the complement of the cumulative distribution function, which plots $P(X | X > x)$; the probability that the random variable is strictly greater than a value of interest. 

Mathematically, we are concerned about $P(X | X \geq x)$. The probability weighting function translates this to a subjective, human definition of probabilty and effectively performs $P()$ specific decision weight for a given payoff we subtract consecutive weights via their ranking $w(p_{i+1})-w(p_i)$ (discontinuity of probability weights is due the mathematical representation of rank above). 



- Source: https://www.jstor.org/stable/pdf/41755005.pdf 


#### Stochastic choice function (to represent variance in actual choice)

Prior studies have found that exogenous factors such as the presentation of decisions introduce noise that effects participant behavior. Thus, choices are not empirically deterministic solely based on highest expected utiltiy. 

The below choice model, inspired by [insert citation] was chosen based on its relative parsimonisity (it only has noise parameter $\tau$) and its computationally tractable closed form log-likelihood. 

https://pmc.ncbi.nlm.nih.gov/articles/PMC9298769/

### Approach: Synthetic validation followed by empirical analysis of human choices.

- Simulation inspiration" original CPt paper; Kahneman and Tversky estimated $\lambda$ and $\beta$ parameters for the CPT piecewise and the two composite CPT probability weighting functions (one for gains and one for losses) using nonlinear regression. 


### Tools: Python, NumPy, Pandas, SciPy, Matplotlib.


### Dataset:

#### Inclusion Criteria
- Only trials before feedback (knowledge of choice consequences) were known to participants. 
- Only non-ambiguous lotteries (probabilities of both lotteries were known to participants) were included. 

#### Training Dataset: [Calibration Data for Choice Prediction Competition 2018 (CPC18)] (https://zenodo.org/records/845873#.WeDg9GhSw2x)

#### Testing Dataset: 

### References:
- https://link.springer.com/article/10.1007/s11166-024-09443-5 
- https://www.youtube.com/watch?v=PoIBGwAJCSQ&t=18s 
- https://nel.mit.edu/wp-content/uploads/2016/10/26probabilitycopy.pdf 
- Bernoulli og paper https://www.jstor.org/stable/1909829?origin=crossref&seq=8 
- https://economics.ucr.edu/wp-content/uploads/2019/10/Sprenger-paper-for-2-4-19-seminar.pdf 