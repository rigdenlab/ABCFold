include { commonFlags; taskEnv; imageFor } from './common'

process PREDICT {
    tag "${id}:${backend}"
    label 'gpu'
    container { imageFor(backend) }

    input:
    tuple val(id), val(backend), path(run_json), path(template_hits)

    output:
    tuple val(id), val(backend), path("out"), emit: result
    tuple val(id), path("out/abcfold_af3_data.json"), emit: af3_json, optional: true

    script:
    // all_chains.m8 must sit next to the run JSON for `abcfold predict`
    """
    ${taskEnv()}
    ${params.abcfold_cmd} predict ${run_json} out --${backend} ${commonFlags()}
    """
}
