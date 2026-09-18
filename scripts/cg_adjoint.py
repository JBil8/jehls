import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg

jax.config.update("jax_enable_x64", True)


def check_cg_adjoint():
    def simple_solve(b):
        # Trivial linear operator: A(x) = x
        def A(x):
            return x

        x_sol, _ = cg(A, b)
        return jnp.sum(x_sol)  # Return scalar for jax.grad

    b_test = jnp.ones(5)

    # Inspect how the CG adjoint is lowered for the iterative solve
    print(jax.make_jaxpr(jax.grad(simple_solve))(b_test))


if __name__ == "__main__":
    check_cg_adjoint()
