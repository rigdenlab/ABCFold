include { commonFlags; backendFlags; taskEnv; coreImage } from './common'

process PREPARE {
    tag "${id}"
    label 'abcfold_core'
    container { coreImage() }

    input:
    tuple val(id), path(input_json)
    val backends

    output:
    tuple val(id), path("prepare/prepared/*.json"), path("prepare/prepared/all_chains.m8"), emit: prepared

    script:
    """
    ${taskEnv()}
    ${params.abcfold_cmd} prepare ${input_json} prepare \\
        ${backendFlags(backends.tokenize(','))} ${commonFlags()}
    # Always emit the template-hits file; empty means "no hits"
    [ -f prepare/prepared/all_chains.m8 ] || : > prepare/prepared/all_chains.m8
    """
}
