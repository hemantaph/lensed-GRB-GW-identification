''' Functions for computing the time-delay, sky map, and light curve Bayes factors for different GRB datasets. '''

try:
    from download_grb import download_light_curve, download_fermi_light_curve, resolve_fermi_bn
except ImportError:  # imported as package submodule
    from .download_grb import download_light_curve, download_fermi_light_curve, resolve_fermi_bn

def get_time_delay(grb_name: str) -> float:
    ''' Computes the time delay for a given GRB name. 
    '''
    # Placeholder for actual time delay computation logic
    # This function should return a float representing the time delay for the given GRB
    return 0.0  # Replace with actual computation

def get_time_delays(grb_name_list: list) -> list:
    ''' Computes the time delays for a list of GRB names. 
    '''
    time_delays = []
    for grb_name in grb_name_list:
        # Placeholder for actual time delay computation logic
        time_delay = get_time_delay(grb_name)
        time_delays.append(time_delay)
    return time_delays

def time_delay_bayes_factor(grb_name_list: list) -> float:
    ''' Computes the time-delay Bayes factor given a list of GRB names. 
    '''
    time_delays = get_time_delays(grb_name_list)
    number_of_images = len(grb_name_list)
    prior_delta_t = get_time_delay_prior(n_detected_images=number_of_images)
    rate_lensing = get_lensing_rate(n_detected_images=number_of_images)
    rate_unlensed = get_unlensed_rate()
    # Evaluate the prior
    prior_evaluation = prior_delta_t(time_delays)
    TLU = (rate_lensing / rate_unlensed) * (prior_evaluation/rate_unlensed ** (number_of_images - 1))
    return TLU

if __name__ == "__main__":
    # Example usage of the functions defined in this module
    print("This module contains utility functions.")
