import sys
with open('benchmarks/SPH-LAMB-OSEEN-VORTEX/args_check.txt', 'w') as f:
    f.write(repr(sys.argv[1:]))
print('args written:', sys.argv[1:])
