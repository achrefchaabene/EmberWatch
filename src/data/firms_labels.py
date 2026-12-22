"""FIRMS hot-spot taxonomy for vegetation-label preparation."""

def is_presumed_vegetation(value):
    # Missing and unknown categories must never silently become vegetation.
    return str(value).strip() == '0'
