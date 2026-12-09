include { commonFlags; taskEnv; imageFor } from './common'

process PREDICT {
    tag "${id}:${backend}"
    label 'gpu'
    container { imageFor(backend) }

    input:
    tuple val(id), val(backend), path(run_json), path(template_hits)

    output:
    tuple val(id), val(backend), path("out"), emit: result
    tuple val(id), path("out/af3_json/*.json"), emit: af3_json, optional: true

    script:
    // all_chains.m8 must sit next to the run JSON for `abcfold predict`
    """
    ${taskEnv()}
    ${params.abcfold_cmd} predict ${run_json} out --${backend} ${commonFlags()}
    """

    stub:
    // -stub runs (tests): a fake backend folder that holds the input JSON.
    // params.stub_fail_backends makes a backend fail, to test that the
    // report still runs without it.
    def fail = params.stub_fail_backends.toString().tokenize(', ')
    def fail_cmd = backend in fail ? "echo 'stub: ${backend} fails on purpose' >&2; exit 1" : ''
    def af3_cmd = backend == 'alphafold3'
        ? "mkdir -p out/af3_json && echo '{\"stub_from\": \"alphafold3\"}' > out/af3_json/${run_json.name}"
        : ''
    """
    ${fail_cmd}
    mkdir -p out/${backend}_${id}
    cp ${run_json} out/${backend}_${id}/input.json
    ${af3_cmd}
    """
}
