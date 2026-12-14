# Derivations used in the code

All identities below are also checked numerically in `tests/test_csak.py`.

Notation: $k_1(t)=t-\tfrac12$, $k_2(t)=\tfrac12\big(k_1(t)^2-\tfrac1{12}\big)$,
$k_4(t)=\tfrac1{24}\big(t^4-2t^3+t^2-\tfrac1{30}\big)$ (scaled Bernoulli polynomials).

## 1. Stump kernel

$\phi_s(u)=\mathbb 1[u>s]-(1-s)$, $s\sim U[0,1]$. For $u\le v$:

$$\int_0^1\phi_s(u)\phi_s(v)\,ds=\underbrace{\int_0^1 \mathbb 1[s<u]\,ds}_{u}
-\int_0^u(1-s)ds-\int_0^v(1-s)ds+\int_0^1(1-s)^2ds
= \tfrac{u^2}{2}+\tfrac{v^2}{2}-v+\tfrac13 .$$

Expanding $k_1(u)k_1(v)+k_2(v-u)$ for $u\le v$ gives the same polynomial, hence
$R(u,v)=k_1(u)k_1(v)+k_2(|u-v|)=\mathbb E_s[\phi_s(u)\phi_s(v)]$.

Bin version (threshold restricted to $[a,c]$, $m(x)=\min(\max(x,a),c)$,
$P(x)=x-x^2/2$, $Q(x)=-(1-x)^3/3$):

$$R_{[a,c]}(u,v)=\big(m(\min(u,v))-a\big)-\big(P(m(u))-P(a)\big)-\big(P(m(v))-P(a)\big)+Q(c)-Q(a).$$

## 2. Hinge kernel

$\psi_s(u)=(u-s)_+-(1-s)u+\tfrac{s(1-s)}2$. For every $s$: $\int_0^1\psi_s(u)du=0$ and
$\psi_s(0)=\psi_s(1)$. For $f\in H^2[0,1]$ with $\int f=0$, $f(0)=f(1)$, Taylor's formula
$f(u)=f(0)+f'(0)u+\int_0^1(u-s)_+f''(s)ds$ together with the two constraints gives
$f'(0)=-\int(1-s)f''$ and $f(0)=-\tfrac12f'(0)-\tfrac12\int(1-s)^2f''$, hence
$f(u)=\int_0^1 f''(s)\psi_s(u)\,ds$. The map $w\mapsto\int w\,\psi_s\,ds$ is an isometry
from $L^2[0,1]$ onto that space with norm $\|f''\|_2$, so
$\int\psi_s(u)\psi_s(v)ds$ is its reproducing kernel; by uniqueness it equals Wahba's
$k_2(u)k_2(v)-k_4(|u-v|)$. The code uses $H=360\,[k_2(u)k_2(v)-k_4(|u-v|)]$.

## 3. Gram integral of the stump kernel (for exact Sobol indices)

With $x=\min(u,v)$, $y=\max(u,v)$ (sympy, three pieces $[0,x],[x,y],[y,1]$):

$$\int_0^1 R(u,t)R(v,t)dt=-\tfrac{x^4}{24}-\tfrac{x^2y^2}{4}+\tfrac{x^2y}{2}-\tfrac{x^2}{6}-\tfrac{y^4}{24}+\tfrac{y^3}{6}-\tfrac{y^2}{6}+\tfrac1{45}.$$

For mixtures of components the code uses composite midpoint quadrature with 1024 nodes.

## 4. Gradient of the log marginal likelihood

$C=sK+\sigma^2I$, $A=C^{-1}Y$ ($Y\in\mathbb R^{n\times m}$), $W=AA^\top-mC^{-1}$:
$\partial\,\text{NLML}/\partial\theta=-\tfrac12\langle W,\partial C/\partial\theta\rangle_F$.
For the full ANOVA product $K=\prod_j(1+a_j)$, $a_j=\sum_b w_{jb}P_{jb}$:
$\partial K/\partial w_{jb}=P_{jb}\odot K\oslash(1+a_j)$ (entries with $1+a_j=0$ are
recomputed as the product of the other factors). For order $\le2$:
$\partial K/\partial a_j=1+e_1-a_j$ with $e_1=\sum_l a_l$.
