# -*- coding: utf-8 -*-
"""
Created on Sun Aug 24 15:11:37 2025

@author: AGBABIAKA
"""
import numpy as np
import pymc as pm
import matplotlib.pyplot as plt
import arviz as az
import pandas as pd 

# Set random seed
np.random.seed(42) 

# Setup variables
dlh_pr = np.array([0.7508, 0.6868, 0.5952])
theta = np.array([0, 20, 50, 70, 90])
q_BA = np.array([0.1543, 0.1095, 0.0448, 0.0247, 0]) 
q_CA = np.array([0.1543, 0.1272, 0.0730, 0.0306, 0])
q_DA = np.array([0.1760, 0.1398, 0.0836, 0.0836, 0])

# Combine all DLH experiments
theta_all = np.tile(theta, 3)
phi_r_all = np.concatenate([np.full(len(theta), p) for p in dlh_pr])
q_all = np.concatenate([q_BA, q_CA, q_DA])

# Normalize inputs
theta_norm = (theta_all - theta_all.min()) / (theta_all.max() - theta_all.min())
phi_r_min = dlh_pr.min()
phi_r_max = dlh_pr.max()
phi_r_norm = (phi_r_all - phi_r_min) / (phi_r_max - phi_r_min) 

# Build model
with pm.Model() as cond_density_model_dlh:
    theta_data = pm.Data("theta", theta_norm)
    phi_r_data = pm.Data("phi_r", phi_r_norm)
    q_obs_data = pm.Data("q_obs", q_all)

    baseflux = pm.HalfNormal("baseflux", sigma=0.01)
    w_theta = pm.Normal("w_theta", mu=0, sigma=1)
    w_phi = pm.Normal("w_phi", mu=0, sigma=1)
    w_inter = pm.Normal("w_inter", mu=0, sigma=1)

    # Linear predictor (enforce positivity with softplus)
    mu_q_raw = baseflux + w_theta * theta_data + w_phi * phi_r_data + w_inter * theta_data * phi_r_data
    mu_q = pm.Deterministic("mu_q", pm.math.exp(mu_q_raw)) 

    # Noise prior (HalfNormal more stable than Exponential)
    sigma_q = pm.HalfNormal("sigma_q", sigma=0.1)

    # Likelihood (HalfNormal instead of Gamma)
    q_likelihood = pm.HalfNormal("q_likelihood", sigma=sigma_q, observed=q_obs_data)

if __name__ == '__main__':
    # Sampling
    with cond_density_model_dlh:
        trace_dlh = pm.sample(
            5000, tune=2000, target_accept=0.97, return_inferencedata=True, random_seed=42
        )
        post_pred_dlh = pm.sample_posterior_predictive(
            trace_dlh, var_names=["q_likelihood"], return_inferencedata=True, random_seed=42
        )

    # Plot posterior predictive
    ppc = post_pred_dlh.posterior_predictive["q_likelihood"].values.flatten()
    plt.figure(figsize=(14, 10))
    plt.hist(ppc, bins='auto', density=True, alpha=0.35, label="Posterior predictive q")
    plt.hist(q_all, bins='auto', density=True, alpha=0.6, edgecolor="k", label="Observed lab q")
    plt.xlabel("q")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig("Predictive_Post_plot_dlh5", dpi=300, bbox_inches='tight')
    plt.show()

    # Prior predictive
    with cond_density_model_dlh:
        pior_pred_dlh = pm.sample_prior_predictive(draws=3000,
                                                  var_names=['q_likelihood'],
                                                  random_seed=42, return_inferencedata=True)

    prior_samples = pior_pred_dlh.prior_predictive["q_likelihood"].values.flatten()
    plt.figure(figsize=(14, 10))
    plt.hist(prior_samples, bins=100, density=True, alpha=0.4, label="Prior Predictive q")
    plt.hist(q_all, bins=30, density=True, alpha=0.6, edgecolor="k", label="Observed lab q")
    plt.xlabel("q", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.xlim(0, 1.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig("Prior_Predictive_Histogram_DLH5.png", dpi=300, bbox_inches='tight')
    plt.show()

    # Trace plots
    chain_colors = ['red','blue','orange','green']
    dlh_pplot = ['w_theta','w_phi','baseflux','sigma_q']
    fig_trace_dlh = az.plot_trace(trace_dlh, var_names=dlh_pplot, figsize=(14,10), chain_prop={'color':chain_colors}, legend=True)
    for i, ax in enumerate(fig_trace_dlh.flatten()):
        if i % 2 == 0:
            ax.set_ylabel("Density")
            ax.set_xlabel("Sample value")
        else:
            ax.set_ylabel("Raw sampled value")
            ax.set_xlabel("Sampling step")
    plt.tight_layout()
    plt.savefig("Trace_plot_alh3", dpi=300, bbox_inches='tight')
    plt.show()

    # Summary
    az.summary(trace_dlh).to_csv('dlh_Diagnostic_Summary.csv')

    # Posterior plots
    fig_post_dlh = az.plot_posterior(trace_dlh, var_names=dlh_pplot, figsize=(14,10), hdi_prob=0.95, kind='kde')
    for ax in fig_post_dlh.flatten():
        ax.set_xlabel("Parameter value")
        ax.set_ylabel("Posterior density")
    plt.tight_layout()
    plt.savefig("Posterior_plot_dlh5", dpi=300, bbox_inches='tight')
    plt.show()

    # ArviZ PPC
    dlh_pairss = {'q_likelihood': 'q_likelihood'}
    fig_post_pred_dlh = az.plot_ppc(post_pred_dlh, data_pairs=dlh_pairss, var_names=['q_likelihood'], figsize=(14,10), group='posterior', num_pp_samples=200)
    fig_post_pred_dlh.set_xlim(0,0.1)
    fig_post_pred_dlh.set_ylabel("Density", fontsize=12)
    fig_post_pred_dlh.set_xlabel("Sample value", fontsize=12)
    plt.tight_layout()
    plt.savefig("Predictive_Post_plot_dlh_ppc5", dpi=300, bbox_inches='tight')
    plt.show()

    # Predictive performance
    ppc_r = post_pred_dlh.posterior_predictive["q_likelihood"].stack(s=("chain","draw")).values
    ppc_r_mean = ppc_r.mean(axis=1)
    ppc_r_lo = np.quantile(ppc_r, 0.025, axis=1)
    ppc_r_hi = np.quantile(ppc_r, 0.975, axis=1)
    coverage = ((q_all >= ppc_r_lo) & (q_all <= ppc_r_hi)).mean()
    rmse = np.sqrt(np.mean((ppc_r_mean - q_all)**2)) 
    print(f"✅ 95% predictive coverage: {coverage:.1%}")
    print(f"✅ RMSE: {rmse:.5f}")
    with open("confidenc_dlh.txt","w") as f:
        f.write("DLH\n")
        f.write(f"95% predictive coverage: {coverage:.1%}\n")
        f.write(f"✅ RMSE: {rmse:.5f}\n")

    ## Comparison
    # Declare variables
    n_samples = 1000  # how many pairs you want
    theta_rand = np.random.uniform(0, 90, size=n_samples)
    phi_r_rand = np.random.uniform(0.5952, 0.7508, size=n_samples)

    # Equations from literature review
    def v_dlh(theta):
        # VS model for Ascending Flow (AF)
        return (-3.68e-7) * theta**3 + 5.11e-5 * theta**2 - 7.00e-3 * theta + 4.88e-1

    def s_dlh(theta, phi_r, c):
        c = 0
        x = theta * phi_r * c
        y = theta * c
        exp_q = 0.9015 - 0.00190 * theta + 0.2033 * phi_r - 0.0049 * x + 0.0055 * y
        return np.exp(exp_q)

    # Answer holders
    v_space = []
    exp_space = []

    # Model loop
    for thetaa, phii in zip(theta_rand, phi_r_rand):
        vq = v_dlh(thetaa) 
        eq = s_dlh(thetaa, phii, c=1)
        v_space.append(vq) 
        exp_space.append(eq)

    # Table for the estimated q
    df_models = pd.DataFrame({'Theta': theta_rand, 'Phi_r': phi_r_rand,
                              'v_dlh (q)': v_space, 's_dlh (q)': exp_space})

    print(df_models)  

    # Normalizing the input parameters since same was done for training bayesian model
    theta_norm_rand = (theta_rand - theta_all.min()) / (theta_all.max() - theta_all.min())
    phi_r_norm_rand = (phi_r_rand - dlh_pr.min()) / (dlh_pr.max() - phi_r_min)

    # Input into the bayesian model as a conditional to get the qs
    with cond_density_model_dlh:
        pm.set_data({'theta': theta_norm_rand, 'phi_r': phi_r_norm_rand})
        mu_pred = pm.sample_posterior_predictive(trace_dlh,
                                                var_names=['mu_q'],
                                                return_inferencedata=True,
                                                random_seed=42, predictions=True)

    # Get out the generated values from the Posterior Predictive Values
    mu_pred_values = mu_pred.predictions["mu_q"].stack(samples=("chain", "draw")).values
    mu_mean = mu_pred_values.mean(axis=1)                     # Posterior mean for each input
    mu_lower = np.quantile(mu_pred_values, 0.025, axis=1)     # Lower bound (2.5% quantile)
    mu_upper = np.quantile(mu_pred_values, 0.975, axis=1)     # Upper bound (97.5% quantile)

    # Append to the created DF
    df_models['Bay (q)'] = mu_mean
    df_models['Bay Lower'] = mu_lower
    df_models['Bay Upper'] = mu_upper

    # Export the CSV
    df_models.to_csv('Mean Comparison.csv', index=False)

# sigma_q_raw = pm.Exponential("sigma_q_raw", lam=10.0)
# sigma_q = pm.math.clip(sigma_q_raw, 1e-3, np.inf)