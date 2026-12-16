import orekit_jpype as orekit

# Start the Java Virtual Machine.
orekit.initVM()

# Import Orekit Java classes only after starting the JVM.
from org.orekit.utils import Constants

print("Orekit and Java are working.")
print("Earth gravitational parameter:")
print(Constants.WGS84_EARTH_MU)
