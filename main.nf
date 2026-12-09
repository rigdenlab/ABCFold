#!/usr/bin/env nextflow
/*
 * ABCFold as a Nextflow pipeline.
 *
 *   PREPARE  (core image)    : check the input JSON, MMseqs2 MSA, templates
 *   PREDICT  (backend image) : one task per input x backend, on a GPU
 *   REPORT   (core image)    : ipSAE, plots, output_models/ and index.html
 *
 * Each stage calls `abcfold prepare|predict|report`, so the pipeline and the
 * `abcfold` command give the same results. See README "Running with Nextflow".
 */

include { PREPARE }                  from './nextflow/modules/prepare'
include { PREDICT }                  from './nextflow/modules/predict'
include { PREDICT as PREDICT_AF3 }   from './nextflow/modules/predict'
include { REPORT }                   from './nextflow/modules/report'
include { imageFor; reportImage; coreImage } from './nextflow/modules/common'

workflow {
    def all_backends = ['alphafold3', 'boltz', 'chai1', 'protenix', 'openfold3',
                        'rosettafold3', 'intellifold', 'opendde', 'esmfold2']
    if (!params.input) {
        error "Give the input with --input <file.json | folder | glob>"
    }
    def backends = params.backends.toString().tokenize(', ').collect { name -> name.trim() }
    def unknown = backends - all_backends
    if (unknown) {
        error "Unknown backend(s): ${unknown.join(', ')}. Use: ${all_backends.join(', ')}"
    }

    // The images come from scripts/setup_containers.sh, a separate step: the
    // pipeline never builds or pulls them. Stop before any task if one is
    // missing (a registry URI such as docker://... is not checked).
    if (workflow.containerEngine && !workflow.stubRun) {
        def images = [coreImage(), reportImage()] + backends.collect { name -> imageFor(name) }
        def missing = images.findAll { img -> img && !img.toString().contains('://') && !file(img).exists() }.unique()
        if (missing) {
            error "Missing container image(s):\n  ${missing.join('\n  ')}\n" +
                "Get them first (a separate step), for example:\n" +
                "  scripts/setup_containers.sh --backends ${backends.join(',')} --image-dir ${params.image_dir}\n" +
                "or give the image folder with --image_dir."
        }
    }

    // Apptainer can only bind a folder that exists: make it before any task
    if (params.weights_dir) {
        file(params.weights_dir).mkdirs()
    }

    def input_path = file(params.input)
    def inputs = input_path.isDirectory()
        ? channel.fromPath("${params.input}/*.json", checkIfExists: true)
        : channel.fromPath(params.input, checkIfExists: true)

    // id = the file name without .json; it names the output folder
    PREPARE(inputs.map { json -> tuple(json.baseName, json) }, backends.join(','))

    // prepared: [id, prepared.json, template hits (or [])]
    def prepared = PREPARE.out.prepared
    def predict_in
    def af3_results = channel.empty()

    if ('alphafold3' in backends) {
        PREDICT_AF3(prepared.map { id, json, hits -> tuple(id, 'alphafold3', json, hits) })
        af3_results = PREDICT_AF3.out.result
        // Without MMseqs2 the other backends use the MSA from the AlphaFold3
        // data pipeline (as `abcfold` does). With MMseqs2 they run at once.
        def base = params.mmseqs2
            ? prepared
            : PREDICT_AF3.out.af3_json.join(prepared).map { id, af3_json, _json, hits -> tuple(id, af3_json, hits) }
        predict_in = base.combine(channel.fromList(backends - ['alphafold3']))
            .map { id, json, hits, backend -> tuple(id, backend, json, hits) }
    } else {
        predict_in = prepared.combine(channel.fromList(backends))
            .map { id, json, hits, backend -> tuple(id, backend, json, hits) }
    }

    PREDICT(predict_in)

    // A backend that fails is left out of the report; the others still show.
    def grouped = PREDICT.out.result.mix(af3_results)
        .groupTuple()
        .join(prepared)
        .map { id, names, dirs, json, _hits -> tuple(id, names, dirs, json) }

    REPORT(grouped)
}
