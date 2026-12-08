# Bayes Factor Calculation of sky maps for GRB250702D, GRB250702B, and GRB250702E

$$
\begin{align}
{\rm BF} &= \int_0^{2\pi} \int_{0}^{\pi} \frac{P(\alpha, \delta\mid d_1)\, P_2(\alpha, \delta\mid d_2)\, P_3(\alpha, \delta\mid d_3)\, d\delta\, d\alpha}{(P(\alpha)\, P(\delta))^2} \\
&= \int_0^{2\pi} \int_{0}^{\pi} \frac{P(\alpha, \delta\mid d_1)\, P_2(\alpha, \delta\mid d_2)\, P_3(\alpha, \delta\mid d_3)\, d\delta\, d\alpha}{(P(\alpha)\, P(\delta))^2} \frac{P_o(\alpha)\, P_o(\delta)}{P_o(\alpha)\, P_o(\delta)} \\
&= \Big\langle \frac{P(\alpha, \delta\mid d_1)\, P_2(\alpha, \delta\mid d_2)\, P_3(\alpha, \delta\mid d_3)}{(P(\alpha)\, P(\delta))^2 \, P_o(\alpha)\, P_o(\delta)} \Big\rangle_{P_o(\alpha)\, P_o(\delta)} \\
&= 2\pi^2 \, \Big\langle \frac{P(\alpha, \delta\mid d_1)\, P_2(\alpha, \delta\mid d_2)\, P_3(\alpha, \delta\mid d_3)}{(P(\alpha)\, P(\delta))^2} \Big\rangle_{P_o(\alpha)\, P_o(\delta)}
\end{align}
$$

where $P_o$ is the uniform distribution over the interval