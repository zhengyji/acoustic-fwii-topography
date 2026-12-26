def mpi_prefix(ranks, threads, per_node, per_package=None):
    if any(type(v) is not int or v < 1 for v in (ranks, threads, per_node)):
        raise ValueError('MPI ranks, threads and ranks per node must be positive integers')
    mapping = f'ppr:{per_node}:node:PE={threads}'
    if per_package is not None:
        if type(per_package) is not int or per_package < 1:
            raise ValueError('Ranks per package must be a positive integer')
        if ranks == 1:
            # Saved single-shot synthetics still use only one rank/one package.
            count = 1
        else:
            if per_node % per_package or ranks % per_node:
                raise ValueError('Package mapping requires balanced complete nodes')
            count = per_package
        mapping = f'ppr:{count}:package:PE={threads}:CORECPUS'
    return ['mpirun', '-np', str(ranks), '--map-by', mapping, '--bind-to', 'core']
