include { commonFlags; backendFlags; taskEnv; reportImage } from './common'

process REPORT {
    tag "${id}"
    label 'abcfold_report'
    container { reportImage() }
    publishDir "${params.outdir}", mode: params.publish_mode

    input:
    tuple val(id), val(backends), path(pred_dirs, stageAs: 'pred_?/*'), path(run_json)

    output:
    path("${id}")

    script:
    def self_contained = params.self_contained ? '--self_contained' : ''
    """
    ${taskEnv()}
    mkdir -p ${id}
    # Bring every backend's output into one folder (copy, not links: the
    # report renames and rewrites files)
    for d in pred_*/out; do cp -rL "\$d"/. ${id}/; done
    ${params.abcfold_cmd} report ${run_json} ${id} \\
        ${backendFlags(backends)} ${commonFlags()} --no_server ${self_contained}
    """

    stub:
    // -stub runs (tests): collect the folders and list the backends
    """
    mkdir -p ${id}
    for d in pred_*/out; do cp -rL "\$d"/. ${id}/; done
    echo '<html><body>backends: ${backends.sort(false).join(',')}</body></html>' > ${id}/index.html
    """
}
