from hypothesis import settings

# The gate draws the same examples on every run, as Hypothesis does on CI. Before a release the property tests run once
# more on fresh examples (pytest --hypothesis-profile=fresh); a failure prints the blob that reproduces it.
settings.register_profile("fresh", settings.get_profile("ci"), derandomize=False)
settings.load_profile("ci")
