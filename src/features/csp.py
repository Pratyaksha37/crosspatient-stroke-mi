from mne.decoding import CSP


def make_csp(n_components: int = 6, reg="oas", cov_est="concat") -> CSP:
    return CSP(
        n_components=n_components, reg=reg, log=True, norm_trace=False, cov_est=cov_est, rank="full"
    )
