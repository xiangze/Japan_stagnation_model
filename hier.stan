// Country-hierarchical single-attractor inflation-anchor model (non-centred)
data {
  int<lower=1> T;                 // years 1996..2019 after the initial year
  int<lower=1> C;                 // countries
  matrix[T, C] pi;                // CPI inflation (0 where missing)
  array[T, C] int<lower=0, upper=1> obs;
  matrix[T, C] s;                 // % change of oil in local currency
  matrix[T, C] s_lag;
  array[T, C] int<lower=0, upper=1> elb;
  matrix[T, C] pistar;
  vector[C] x0;                   // initial anchor (1992-95 mean)
}
parameters {
  real mu_k;  real<lower=0> tau_k;  vector[C] z_k;
  real mu_l;  real<lower=0> tau_l;  vector[C] z_l;
  real mu_t;  real<lower=0> tau_t;  vector[C] z_t;
  real mu_s;  real<lower=0> tau_s;  vector[C] z_s;
  real k2;
  real lthE;
}
transformed parameters {
  vector[C] kap = mu_k + tau_k * z_k;
  vector[C] lam = inv_logit(mu_l + tau_l * z_l);
  vector[C] thN = inv_logit(mu_t + tau_t * z_t);
  vector[C] sig = exp(mu_s + tau_s * z_s);
  real thE = inv_logit(lthE);
}
model {
  mu_k ~ normal(0.02, 0.02);  tau_k ~ normal(0, 0.02);
  mu_l ~ normal(0, 1.5);      tau_l ~ normal(0, 1);
  mu_t ~ normal(-1, 1.5);     tau_t ~ normal(0, 1);
  mu_s ~ normal(0, 1);        tau_s ~ normal(0, 0.5);
  k2 ~ normal(0.01, 0.02);    lthE ~ normal(-2, 1.5);
  z_k ~ std_normal(); z_l ~ std_normal(); z_t ~ std_normal(); z_s ~ std_normal();
  for (c in 1:C) {
    real x = x0[c];
    for (t in 1:T) {
      real th = elb[t, c] == 1 ? thE : thN[c];
      real mu = x + kap[c] * s[t, c] + k2 * s_lag[t, c];
      real p = obs[t, c] == 1 ? pi[t, c] : mu;
      if (obs[t, c] == 1 && t > 1)
        pi[t, c] ~ normal(mu, sig[c]);
      x = x + lam[c] * (p - x) + th * (pistar[t, c] - x);
    }
  }
}
