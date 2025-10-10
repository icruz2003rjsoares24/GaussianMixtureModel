
import time

import numpy as np

from scipy.special import gammaln
from scipy.special import multigammaln
from scipy.special import psi

from sklearn.cluster import kmeans_plusplus

from scipy.special import softmax

from scipy.special import xlogy

class GaussianMixtureModel:

    def __init__(self, X : np.ndarray, M : int, BATCH_SIZE : int = 1, FR : float = 0.95) -> None:
        
        self.X = X

        self.N, self.D = self.X.shape

        self.M = M

        self.alpha_0 = 1

        self.tau_0 = 1

        self.mu_0 = np.zeros(shape = self.D)

        self.nu_0 = self.D + 2

        self.Phi_0 = np.identity(n = self.D)

        self.Psi_0 = np.linalg.inv(self.Phi_0)

        self.E_log_pi = np.zeros(shape = self.M)

        self.E_log_det_Lambda = np.zeros(shape = self.M)

        self.gamma_hat = np.zeros(shape = (self.N, self.M))

        self.gamma = np.zeros(shape = (self.N, self.M))

        self.N_barra_hat = np.zeros(shape = self.M)

        self.N_barra = np.zeros(shape = self.M)

        self.X_barra_hat = np.zeros(shape = (self.M, self.D))

        self.X_barra = np.zeros(shape = (self.M, self.D))

        self.S_barra_hat = np.zeros(shape = (self.M, self.D, self.D))

        self.S_barra = np.zeros(shape = (self.M, self.D, self.D))

        self.alpha = np.zeros(shape = self.M)

        self.tau = np.zeros(shape = self.M)

        self.mu = np.zeros(shape = (self.M, self.D))

        self.nu = np.zeros(shape = self.M)

        self.Phi = np.zeros(shape = (self.M, self.D, self.D))

        self.Psi = np.zeros(shape = (self.M, self.D, self.D))

        self.E_log_p_pi = 0

        self.E_log_p_Z_mid_pi_hat = 0

        self.E_log_p_Z_mid_pi = 0

        self.E_log_p_Lambda = 0

        self.E_log_p_mu_mid_Lambda = 0

        self.E_log_p_X_mid_eta_hat = 0

        self.E_log_p_X_mid_eta = 0

        self.E_log_p = 0

        self.E_log_q_pi = 0

        self.E_log_q_Z_hat = 0

        self.E_log_q_Z = 0

        self.E_log_q_Lambda = 0

        self.E_log_q_mu_mid_Lambda = 0

        self.E_log_q = 0

        self.ELBO = 0

        self.HISTORY = []

        self.FR = FR

        self.LR = 1

        self.Z = np.zeros(shape = self.N)

        self.pi = np.zeros(shape = self.M)

        self.Sigma = np.zeros(shape = (self.M, self.D, self.D))

        self.Lambda = np.zeros(shape = (self.M, self.D, self.D))

        self.EPOCHS = 0

        self.BATCH = 0

        self.BATCH_SIZE = BATCH_SIZE

        self.MINI_BATCH = np.zeros(shape = self.BATCH_SIZE)

        self.STEP = 0

        self.INDICES = np.arange(start = 0, stop = self.N)

        self.RAE = 0

        self.TIME = 0

    def initialize_parameters(self) -> None:

        self.alpha = np.repeat(self.alpha_0, repeats = self.M)

        self.tau = np.repeat(self.tau_0, repeats = self.M)

        self.mu = kmeans_plusplus(X = self.X, n_clusters = self.M)[0]

        self.nu = np.repeat(self.nu_0, repeats = self.M)

        self.Phi = np.tile(self.Phi_0, reps = (self.M, 1, 1))

        self.Psi = np.tile(self.Psi_0, reps = (self.M, 1, 1))

    def update_MINI_BATCH(self) -> None:

        LOWER = (self.BATCH - 1)*self.BATCH_SIZE

        UPPER = min(self.BATCH*self.BATCH_SIZE, self.N)

        self.MINI_BATCH = self.INDICES[LOWER:UPPER]

    def update_E_log_pi(self) -> None:

        self.E_log_pi = psi(1 + self.N_barra) - psi(1 + self.N_barra + self.alpha)

        self.E_log_pi += np.cumsum(psi(self.alpha) - psi(1 + self.N_barra + self.alpha))

        self.E_log_pi -= psi(self.alpha) - psi(1 + self.N_barra + self.alpha)

    def update_E_log_det_Lambda(self) -> None:

        self.E_log_det_Lambda = np.add.outer(self.nu, 1 - np.arange(start = 1, stop = self.D))/2

        self.E_log_det_Lambda = psi(self.E_log_det_Lambda).sum(axis = 1)

        self.E_log_det_Lambda += np.linalg.slogdet(self.Psi)[1] + self.D*np.log(2)

    def update_gamma_hat(self) -> None:

        self.gamma_hat = np.expand_dims(self.X[self.MINI_BATCH], axis = 1) - np.expand_dims(self.mu, axis = 0)

        self.gamma_hat = np.einsum('smD, mDd, smd -> sm', self.gamma_hat, self.Psi, self.gamma_hat)

        self.gamma_hat = self.E_log_pi - self.nu/2*self.gamma_hat

        self.gamma_hat += (self.E_log_det_Lambda - self.D/self.tau)/2

        self.gamma_hat = softmax(self.gamma_hat, axis = 1)

    def update_gamma(self) -> None:

        self.gamma[self.MINI_BATCH] = self.gamma_hat

    def update_N_barra_hat(self) -> None:

        self.N_barra_hat = self.N/self.BATCH_SIZE*self.gamma_hat.sum(axis = 0)

    def update_N_barra(self) -> None:

        self.N_barra = (1 - self.LR)*self.N_barra + self.LR*self.N_barra_hat

    def update_X_barra_hat(self) -> None:

        self.X_barra_hat = self.N/self.BATCH_SIZE*(self.gamma_hat.T @ self.X[self.MINI_BATCH])

        self.X_barra_hat /= np.expand_dims(self.N_barra_hat, axis = 1)

    def update_X_barra(self) -> None:

        self.X_barra = (1 - self.LR)*self.X_barra + self.LR*self.X_barra_hat

    def update_S_barra_hat(self) -> None:

        self.S_barra_hat = np.expand_dims(self.X[self.MINI_BATCH], axis = 1) - np.expand_dims(self.X_barra_hat, axis = 0)

        self.S_barra_hat =  self.N/self.BATCH_SIZE*np.einsum('nm, nmD, nmd -> mDd', self.gamma_hat, self.S_barra_hat, self.S_barra_hat)

        self.S_barra_hat /= np.expand_dims(self.N_barra_hat, axis = (1, 2))

    def update_S_barra(self) -> None:

        self.S_barra = (1 - self.LR)*self.S_barra + self.LR*self.S_barra_hat

    def update_alpha(self) -> None:

        self.alpha = self.alpha_0 + np.cumsum(self.N_barra[::-1])[::-1]

        self.alpha -= self.N_barra

    def update_tau(self) -> None:

        self.tau = self.tau_0 + self.N_barra

    def update_mu(self) -> None:

        self.mu = np.expand_dims(self.N_barra, axis = 1)*self.X_barra

        self.mu += self.tau_0*self.mu_0

        self.mu /= np.expand_dims(self.tau, axis = 1)

    def update_nu(self) -> None:

        self.nu = self.nu_0 + self.N_barra

    def update_Phi(self) -> None:

        self.Phi = np.einsum('mD, md -> mDd', self.X_barra - self.mu_0, self.X_barra - self.mu_0)

        self.Phi *= np.expand_dims(self.tau_0*self.N_barra/self.tau, axis = (1, 2))

        self.Phi += np.expand_dims(self.N_barra, axis = (1, 2))*self.S_barra + self.Phi_0

    def update_Psi(self) -> None:

        self.Psi = np.linalg.inv(self.Phi)

    def update_parameters(self) -> None:

        self.update_E_log_pi()

        self.update_E_log_det_Lambda()

        self.update_gamma_hat()

        self.update_gamma()

        self.update_N_barra_hat()

        self.update_N_barra()

        self.update_X_barra_hat()

        self.update_X_barra()

        self.update_S_barra_hat()

        self.update_S_barra()

        self.update_alpha()

        self.update_tau()

        self.update_mu()

        self.update_nu()

        self.update_Phi()

        self.update_Psi()

    def update_E_log_p_pi(self) -> None:

        self.E_log_p_pi = (self.alpha_0 - 1)*(psi(self.alpha) - psi(1 + self.N_barra + self.alpha))

        self.E_log_p_pi += gammaln(1 + self.alpha_0) - gammaln(self.alpha_0)

        self.E_log_p_pi = self.E_log_p_pi[:-1].sum()

    def update_E_log_p_Z_mid_pi_hat(self) -> None:

        self.E_log_p_Z_mid_pi_hat = psi(1 + self.N_barra_hat) - psi(1 + self.N_barra_hat + self.alpha)

        self.E_log_p_Z_mid_pi_hat += np.cumsum(psi(self.alpha) - psi(1 + self.N_barra_hat + self.alpha))

        self.E_log_p_Z_mid_pi_hat -= psi(self.alpha) - psi(1 + self.N_barra_hat + self.alpha)

        self.E_log_p_Z_mid_pi_hat = self.N/self.BATCH_SIZE*np.sum(self.gamma_hat*self.E_log_p_Z_mid_pi_hat)

    def update_E_log_p_Z_mid_pi(self) -> None:

        self.update_E_log_p_Z_mid_pi_hat()

        self.E_log_p_Z_mid_pi = (1 - self.LR)*self.E_log_p_Z_mid_pi + self.LR*self.E_log_p_Z_mid_pi_hat

    def update_E_log_p_Lambda(self) -> None:

        self.E_log_p_Lambda = (self.nu_0*np.linalg.slogdet(self.Psi_0)[1] + (self.nu_0 - self.D - 1)*self.E_log_det_Lambda)/2

        self.E_log_p_Lambda -= self.nu_0*self.D/2*np.log(2) + multigammaln(self.nu_0/2, self.D)

        self.E_log_p_Lambda -= self.nu*np.einsum('Dd, mDd -> m', self.Phi_0, self.Psi)/2

        self.E_log_p_Lambda = self.E_log_p_Lambda.sum()

    def update_E_log_p_mu_mid_Lambda(self) -> None:

        self.E_log_p_mu_mid_Lambda = np.einsum('mD, mDd, md -> m', self.mu - self.mu_0, self.Psi, self.mu - self.mu_0)

        self.E_log_p_mu_mid_Lambda = self.E_log_det_Lambda - self.tau_0*self.nu*self.E_log_p_mu_mid_Lambda

        self.E_log_p_mu_mid_Lambda += self.D*(np.log(self.tau_0/(2*np.pi)) - self.tau_0/self.tau)

        self.E_log_p_mu_mid_Lambda = self.E_log_p_mu_mid_Lambda.sum()/2

    def update_E_log_p_X_mid_eta_hat(self) -> None:

        self.E_log_p_X_mid_eta_hat = np.expand_dims(self.X[self.MINI_BATCH], axis = 1) - np.expand_dims(self.mu, axis = 0)

        self.E_log_p_X_mid_eta_hat = np.einsum('nmD, mDd, nmd -> nm', self.E_log_p_X_mid_eta_hat, self.Psi, self.E_log_p_X_mid_eta_hat)

        self.E_log_p_X_mid_eta_hat = self.E_log_det_Lambda - self.nu*self.E_log_p_X_mid_eta_hat

        self.E_log_p_X_mid_eta_hat -= self.D/self.tau + self.D*np.log(2*np.pi)

        self.E_log_p_X_mid_eta_hat = self.N/self.BATCH_SIZE*np.sum(self.gamma_hat*self.E_log_p_X_mid_eta_hat)/2

    def update_E_log_p_X_mid_eta(self) -> None:

        self.update_E_log_p_X_mid_eta_hat()

        self.E_log_p_X_mid_eta = (1 - self.LR)*self.E_log_p_X_mid_eta + self.LR*self.E_log_p_X_mid_eta_hat

    def update_E_log_p(self) -> None:

        self.update_E_log_p_pi()

        self.E_log_p = self.E_log_p_pi

        self.update_E_log_p_Z_mid_pi()

        self.E_log_p += self.E_log_p_Z_mid_pi

        self.update_E_log_p_Lambda()

        self.E_log_p += self.E_log_p_Lambda

        self.update_E_log_p_mu_mid_Lambda()

        self.E_log_p += self.E_log_p_mu_mid_Lambda

        self.update_E_log_p_X_mid_eta()

        self.E_log_p += self.E_log_p_X_mid_eta

    def update_E_log_q_pi(self) -> None:

        self.E_log_q_pi = (1 + self.N_barra + self.alpha - 2)*psi(1 + self.N_barra + self.alpha)

        self.E_log_q_pi -= (1 + self.N_barra - 1)*psi(1 + self.N_barra) + (self.alpha - 1)*psi(self.alpha)

        self.E_log_q_pi += gammaln(1 + self.N_barra + self.alpha) - gammaln(1 + self.N_barra) - gammaln(self.alpha)

        self.E_log_q_pi = self.E_log_q_pi[:-1].sum()

    def update_E_log_q_Z_hat(self) -> None:

        self.E_log_q_Z_hat = xlogy(self.gamma_hat, self.gamma_hat)

        self.E_log_q_Z_hat = self.N/self.BATCH_SIZE*self.E_log_q_Z_hat.sum()

    def update_E_log_q_Z(self) -> None:

        self.update_E_log_q_Z_hat()

        self.E_log_q_Z = (1 - self.LR)*self.E_log_q_Z + self.LR*self.E_log_q_Z_hat

    def update_E_log_q_Lambda(self) -> None:

        self.E_log_q_Lambda = self.nu*self.D/2*np.log(2) + np.linalg.slogdet(self.Psi)[1]/2

        self.E_log_q_Lambda += multigammaln(self.nu/2, self.D) + self.nu*self.D/2

        self.E_log_q_Lambda -= (self.nu - self.D - 1)/2*self.E_log_det_Lambda

        self.E_log_q_Lambda = self.E_log_q_Lambda.sum()

    def update_E_log_q_mu_mid_Lambda(self) -> None:

        self.E_log_q_mu_mid_Lambda = self.E_log_det_Lambda + self.D*np.log(self.tau/(2*np.pi)) + self.D

        self.E_log_q_mu_mid_Lambda = self.E_log_q_mu_mid_Lambda.sum()/2

    def update_E_log_q(self) -> None:

        self.update_E_log_q_pi()

        self.E_log_q = self.E_log_q_pi

        self.update_E_log_q_Z()

        self.E_log_q += self.E_log_q_Z

        self.update_E_log_q_Lambda()

        self.E_log_q += self.E_log_q_Lambda

        self.update_E_log_q_mu_mid_Lambda()

        self.E_log_q += self.E_log_q_mu_mid_Lambda

    def update_ELBO(self) -> None:

        self.update_E_log_p()

        self.ELBO = self.E_log_p

        self.update_E_log_q()

        self.ELBO -= self.E_log_q

        self.HISTORY.append(self.ELBO)

    def update_STEP(self) -> None:

        self.STEP += 1

    def update_LR(self) -> None:

        self.LR = self.STEP**(-self.FR)

    def estimates_Z(self) -> None:

        self.Z = np.argmax(self.gamma, axis = 1)

    def estimates_pi(self) -> None:

        self.pi = (1 + self.N_barra)/(1 + self.N_barra + self.alpha)

        self.pi *= np.cumprod(self.alpha/(1 + self.N_barra + self.alpha))

        self.pi /= self.alpha/(1 + self.N_barra + self.alpha)

    def estimates_Sigma(self) -> None:

        self.Sigma = self.Phi/(np.expand_dims(self.nu, axis = (1, 2)) - self.D - 1)

    def estimates_Lambda(self) -> None:

        self.Lambda = np.expand_dims(self.nu, axis = (1, 2))*self.Psi

    def estimates_parameters(self) -> None:

        self.estimates_Z()

        self.estimates_pi()

        self.estimates_Sigma()

        self.estimates_Lambda()

    def fit_parameters(self, MAX_EPOCHS : int = 100, TOL : float = 1e-3) -> None:

        self.TIME = time.perf_counter()

        self.initialize_parameters()

        for self.EPOCHS in np.arange(start = 1, stop = MAX_EPOCHS + 1):

            np.random.shuffle(self.INDICES)

            for self.BATCH in np.arange(start = 1, stop = np.ceil(self.N/self.BATCH_SIZE) + 1, dtype = int):

                self.RAE = self.ELBO

                self.update_MINI_BATCH()

                self.update_parameters()
                
                self.update_ELBO()

                self.update_STEP()

                self.update_LR()

                self.RAE -= self.ELBO

                self.RAE = np.abs(self.RAE/self.ELBO)

            if self.RAE < TOL:

                print(f'O algoritmo Convergiu em {self.EPOCHS} Época(s) com um RAE de {self.RAE:0.10f}\n')

                break

            print(f'RAE (Época {self.EPOCHS}): {self.RAE:0.10f}\n')

        self.estimates_parameters()

        self.TIME = time.perf_counter() - self.TIME

        if self.RAE > TOL:

            print(f'O algoritmo não Convergiu\n')

        print(f'Tempo Total em Segundos: {self.TIME:0.10f}')