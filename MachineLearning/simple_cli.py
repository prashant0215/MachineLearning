import sys
print("Script name:", sys.argv[0])
print(f"all arugment:{sys.argv}")
print("Number of arguments:", len(sys.argv))

if (len(sys.argv) > 1):
    print(f"first argument:{sys.argv}")
if (len(sys.argv)> 2):
    print(f"second argument:{sys.argv}")
