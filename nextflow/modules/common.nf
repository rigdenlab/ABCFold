// Flags that every stage gets, so all stages read the input the same way.
def commonFlags() {
    def f = []
    if (params.mmseqs2)            f << '--mmseqs2'
    if (params.mmseqs_database)    f << "--mmseqs_database ${params.mmseqs_database}"
    if (params.templates)          f << '--templates'
    if (params.num_templates)      f << "--num_templates ${params.num_templates}"
    if (params.number_of_models)   f << "--number_of_models ${params.number_of_models}"
    if (params.num_recycles)       f << "--num_recycles ${params.num_recycles}"
    if (params.max_msa_seqs)       f << "--max_msa_seqs ${params.max_msa_seqs}"
    if (params.model_params)       f << "--model_params ${params.model_params}"
    if (params.database_dir)       f << "--database_dir ${params.database_dir}"
    if (params.af3_sif_path)       f << "--af3_sif_path ${params.af3_sif_path}"
    if (params.ligand_smiles)      f << "--ligand_smiles '${params.ligand_smiles}'"
    if (params.ligand_ccd)         f << "--ligand_ccd ${params.ligand_ccd}"
    if (params.ligand_chain)       f << "--ligand_chain ${params.ligand_chain}"
    if (params.abcfold_config)     f << "--config-file ${params.abcfold_config}"
    if (params.extra_args)         f << params.extra_args
    return f.join(' ')
}

def backendFlags(names) {
    return names.collect { name -> "--${name}" }.join(' ')
}

// Shell lines run before abcfold in every task.
def taskEnv() {
    def lines = ["export ABCFOLD_RUNTIME=${params.runtime}"]
    // A host TMPDIR (often node-local on clusters) may not be mounted in the
    // image; micromamba then fails and the backend looks "not installed".
    lines << 'if [ -n "${TMPDIR:-}" ] && [ ! -d "$TMPDIR" ]; then export TMPDIR=/tmp; fi'
    if (params.weights_dir) {
        // Backends keep weights under $HOME (~/.boltz, ~/checkpoint, ...).
        lines << "mkdir -p '${params.weights_dir}'"
        lines << "export HOME='${params.weights_dir}'"
    }
    return lines.join('\n')
}

// Container image for one backend. A per-backend param (for example
// --boltz_image /path/my.sif) wins over <image_dir>/abcfold-<backend>.sif.
// AlphaFold3 has no ABCFold image (licensed weights): with no
// --alphafold3_image it runs with the abcfold on the host (params.abcfold_cmd).
def imageFor(backend) {
    def own = params["${backend}_image"]
    if (own) return own
    if (backend == 'alphafold3') return null
    return "${params.image_dir}/abcfold-${backend}.sif"
}

def coreImage() {
    return params.core_image ?: "${params.image_dir}/abcfold-core.sif"
}

// Boltz affinity (ligands) runs in the Boltz env, so it needs the Boltz image.
def reportImage() {
    return (params.ligand_smiles || params.ligand_ccd) ? imageFor('boltz') : coreImage()
}
