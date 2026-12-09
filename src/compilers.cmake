# Source-pinned RAD engines remain separate executables because their globals,
# BSP structures and floating-point conventions are not interchangeable.
function(lm_replace before after)
    string(FIND "${code}" "${before}" found)
    if(found LESS 0)
        message(FATAL_ERROR "Upstream hook not found in ${family}/${relative}: ${before}")
    endif()
    string(REPLACE "${before}" "${after}" code "${code}")
    set(code "${code}" PARENT_SCOPE)
endfunction()

foreach(family zhlt vhlt sdhlt)
    set(upstream "${DEPS}/compiler-sources/${family}")
    set(rad hlrad)
    if(family STREQUAL sdhlt)
        set(upstream "${upstream}/src/sdhlt")
        set(rad sdHLRAD)
        set(commit df45198b3c03a5a09e9d1aead9c9457e51753e39)
    elseif(family STREQUAL vhlt)
        set(commit 13b83f91d093ef146a9a78834578994d85f99d96)
    else()
        set(commit da4f9d76cf425b06864c29b32dab73892e36a6c6)
    endif()
    if(NOT EXISTS "${upstream}/${rad}/qrad.cpp")
        message(FATAL_ERROR "Missing ${family} sources. Configure the project again to restore dependencies")
    endif()
    set(common blockmem bspfile cmdlib filelib log mathlib messages scriplib threads winding)
    set(engine lerp lightmap mathutil nomatrix qrad qradutil sparse trace transfers transparency vismatrix vismatrixutil)
    if(family STREQUAL zhlt)
        list(APPEND common resourcelock)
    else()
        list(APPEND common cmdlinecfg)
        list(APPEND engine compress loadtextures)
    endif()
    if(family STREQUAL sdhlt)
        list(APPEND engine meshdesc meshtrace progmesh stringlib studio)
    endif()
    set(files)
    foreach(file IN LISTS common)
        list(APPEND files common/${file}.cpp)
    endforeach()
    foreach(file IN LISTS engine)
        list(APPEND files ${rad}/${file}.cpp)
    endforeach()
    file(GLOB headers RELATIVE "${upstream}" "${upstream}/common/*.h" "${upstream}/template/*.h" "${upstream}/${rad}/*.h")
    list(APPEND files ${headers})
    set(sources)
    set(generated "${CMAKE_BINARY_DIR}/compiler-sources/${family}")
    foreach(relative IN LISTS files)
        file(READ "${upstream}/${relative}" code)
        string(REPLACE "\r\n" "\n" code "${code}")
        if(relative STREQUAL "${rad}/qrad.cpp")
            foreach(gather GatherLight GatherRGBLight)
                lm_replace("NamedRunThreadsOn(g_num_patches, g_estimate, ${gather});"
                    "{ lm_native_bounce(&emitlight[0][0][0]); NamedRunThreadsOn(g_num_patches, g_estimate, ${gather}); }")
            endforeach()
            if(family STREQUAL zhlt)
                lm_replace("#include \"cmdlib.h\"" "#include \"cmdlib.h\"\n#include \"zhlt_texlight_bridge.h\"")
                lm_replace("    while (fgets(scan, sizeof(scan), f))"
                    "    LMZhltTexlightConversions lm_texlights(f);\n    while (lm_texlights.read(scan, sizeof(scan)))")
                lm_replace("        if (argCnt == 2)"
                    "        if (lm_texlights.next(argCnt - 1, r, g, b, i)) {}\n        else if (argCnt == 2)")
                lm_replace("    Log(\"[%u texlights parsed from '%s']\\n\\n\", file_texlights, filename);"
                    "    lm_texlights.finish();\n    Log(\"[%u texlights parsed from '%s']\\n\\n\", file_texlights, filename);")
                lm_replace("void            ReadInfoTexlights()\n{"
                    "void            ReadInfoTexlights()\n{\n    LMZhltTexlightConversions lm_texlights;")
                lm_replace("            if (values == 1)"
                    "            if (lm_texlights.next(values, r, g, b, i)) {}\n            else if (values == 1)")
                lm_replace("        Log(\"[%i texlights parsed from info_texlights map entity]\\n\\n\", numtexlights);\n    }"
                    "        Log(\"[%i texlights parsed from info_texlights map entity]\\n\\n\", numtexlights);\n    }\n    lm_texlights.finish();")
                set(gather_result "&addlight[j][0][0]")
                lm_replace("#ifdef ZHLT_TEXLIGHT\n        //LRC        VectorCopy(sum, addlight[j]);"
                    "lm_native_gather_check(j, ${gather_result});\n#ifdef ZHLT_TEXLIGHT\n        //LRC        VectorCopy(sum, addlight[j]);")
            else()
                set(gather_result "&adds[0][0]")
                lm_replace("\t\tvec_t maxlights[ALLSTYLES];"
                    "\t\tlm_native_gather_check(j, ${gather_result});\n\t\tvec_t maxlights[ALLSTYLES];")
            endif()
            lm_replace("        for (k = 0; k < iIndex; k++, tIndex++)"
                "        if (!lm_native_gather_result(j, ${gather_result}))\n        for (k = 0; k < iIndex; k++, tIndex++)")
            lm_replace("int             main(const int argc, char** argv)" "int native_rad_main(const int argc, char** argv)")
            lm_replace("    char global_lights[_MAX_PATH];" "    ReadLightFile(user_rad);\n    ReadInfoTexlights();\n    return;\n    char global_lights[_MAX_PATH];")
            lm_replace("LoadBSPFile(g_source);" "LoadBSPFile(getenv(\"LM_BSP_INPUT\"));\n    lm_native_loaded();")
            lm_replace("WriteBSPFile(g_source);" "lm_native_finish();")
            lm_replace("    RadWorld();" "    lm_mark(LM_GEOMETRY);\n    RadWorld();")
            lm_replace("    CreateDirectLights();" "    lm_mark(LM_DIRECT);\n    CreateDirectLights();")
            lm_replace("    NamedRunThreadsOnIndividual(g_numfaces, g_estimate, BuildFacelights);"
                "    if (!lm_native_build_cuda_facelights(BuildFacelights)) NamedRunThreadsOnIndividual(g_numfaces, g_estimate, BuildFacelights);")
            lm_replace("    DeleteDirectLights();" "    lm_native_structure();\n    DeleteDirectLights();")
            lm_replace("        MakeScalesStub();" "        lm_mark(LM_TRANSFERS);\n        if (!lm_native_transfers_load()) {\n            if (!lm_native_build_cuda_transfers((int)g_method)) MakeScalesStub();\n            lm_native_transfers_save();\n        } else if (lm_native_transfers_audit_begin()) {\n            MakeScalesStub();\n            lm_native_transfers_audit_end();\n        }")
            lm_replace("        BounceLight();" "        lm_mark(LM_BOUNCE);\n        if (!lm_native_run_cuda_bounces()) BounceLight();")
            lm_replace("    FreeTransfers();" "    lm_mark(LM_ENCODE);\n    FreeTransfers();")
            if(NOT family STREQUAL zhlt)
                if(family STREQUAL vhlt)
                    lm_replace("\tNamedRunThreadsOnIndividual (g_numfaces, g_estimate, CreateTriangulations);"
                        "\tif (!lm_native_build_cuda_triangulations()) NamedRunThreadsOnIndividual (g_numfaces, g_estimate, CreateTriangulations);")
                endif()
                lm_replace("\tScaleDirectLights ();" "\tif (!lm_native_process_cuda_lightmaps()) ScaleDirectLights ();")
                lm_replace("\t\tCreateFacelightDependencyList ();" "\t\tif (!lm_native_cuda_active()) CreateFacelightDependencyList ();")
                lm_replace("\t\tNamedRunThreadsOnIndividual (g_numfaces, g_estimate, AddPatchLights);" "\t\tif (!lm_native_cuda_active()) NamedRunThreadsOnIndividual (g_numfaces, g_estimate, AddPatchLights);")
                lm_replace("\t\tFreeFacelightDependencyList ();" "\t\tif (!lm_native_cuda_active()) FreeFacelightDependencyList ();")
                lm_replace("\tMdlLightHack ();" "\tlm_native_flush_encoding();\n\tMdlLightHack ();")
                lm_replace("ParseParamFile (argcold, argvold, argc, argv);" "argc = argcold; argv = argvold; /* Explicit runner arguments only. */")
                lm_replace("\tReduceLightmap();" "\tlm_native_capture();\n\tif (!lm_native_cuda_active()) ReduceLightmap();")
            else()
                lm_replace("    MakeBackplanes();" "    if (!lm_native_cuda_geometry_active()) MakeBackplanes();")
                lm_replace("    MakePatches();" "    if (!lm_native_build_cuda_geometry()) MakePatches();")
                lm_replace("    SortPatches();" "    if (!lm_native_cuda_geometry_active()) SortPatches();")
                lm_replace("    PairEdges();" "    if (!lm_native_cuda_geometry_active()) PairEdges();")
                lm_replace("    PrecompLightmapOffsets();" "    if (!lm_native_prepare_cuda_lightmap_layout()) PrecompLightmapOffsets();")
                lm_replace("VectorSubtract(g_patches[i].totallight[j], g_patches[i].directlight[j], g_patches[i].totallight[j]);"
                    "if (!lm_native_gpu_bounced()) VectorSubtract(g_patches[i].totallight[j], g_patches[i].directlight[j], g_patches[i].totallight[j]);")
                lm_replace("    NamedRunThreadsOnIndividual(g_numfaces, g_estimate, FinalLightFace);"
                    "    if (!lm_native_process_cuda_lightmaps()) NamedRunThreadsOnIndividual(g_numfaces, g_estimate, FinalLightFace);")
            endif()
            if(family STREQUAL sdhlt)
                # SDHLT renamed this function to include texture minimum light.
                string(REPLACE "ReadInfoTexlights();\n    return;" "ReadInfoTexAndMinlights();\n    return;" code "${code}")
            endif()
            set(code "// RadBruter transport, timing and CUDA gather hooks, September 2026.\n#include \"runtime.h\"\n#include \"compiler.h\"\n${code}")
            if(family STREQUAL zhlt)
                string(APPEND code "\n#include \"zhlt_geometry_bridge.h\"\n")
            elseif(family STREQUAL vhlt)
                lm_replace("#include \"qrad.h\"" "#include \"qrad.h\"\n#include \"zhlt_texlight_bridge.h\"")
                lm_replace("void ReadCustomSmoothValue()\n{"
                    "#include \"vhlt_material_bridge.h\"\nvoid ReadCustomSmoothValue()\n{\n    LMVhltMaterialConversions lm_materials(0);")
                lm_replace("\t\t\t\tg_smoothvalues[i] = cos(atof (ep->value) * (Q_PI / 180.0));"
                    "                if (!lm_materials.smooth(atof(ep->value), g_smoothvalues[i])) g_smoothvalues[i] = cos(atof (ep->value) * (Q_PI / 180.0));")
                lm_replace("}\n#endif\n#ifdef HLRAD_TRANSLUCENT\nvoid ReadTranslucentTextures()"
                    "    lm_materials.finish();\n}\n#endif\n#ifdef HLRAD_TRANSLUCENT\nvoid ReadTranslucentTextures()")
                lm_replace("void ReadLightingCone ()\n{"
                    "void ReadLightingCone ()\n{\n    LMVhltMaterialConversions lm_materials(1);")
                lm_replace("\t\t\t\tscale *= DefaultScaleForPower (power);"
                    "                if (!lm_materials.cone(power, scale)) scale *= DefaultScaleForPower(power);")
                lm_replace("}\n#endif\n\nstatic vec_t    getScale"
                    "    lm_materials.finish();\n}\n#endif\n\nstatic vec_t    getScale")
                lm_replace("    while (fgets(scan, sizeof(scan), f))"
                    "    LMZhltTexlightConversions lm_texlights(f);\n    while (lm_texlights.read(scan, sizeof(scan)))")
                lm_replace("        if (argCnt == 2)"
                    "        if (lm_texlights.next(argCnt - 1, r, g, b, i)) {}\n        else if (argCnt == 2)")
                lm_replace("\tfclose (f); //--vluzacn" "    lm_texlights.finish(); // Reader owns and closes the file.")
                lm_replace("void            ReadInfoTexlights()\n{"
                    "void            ReadInfoTexlights()\n{\n    LMZhltTexlightConversions lm_texlights;")
                lm_replace("            if (values == 1)"
                    "            if (lm_texlights.next(values, r, g, b, i)) {}\n            else if (values == 1)")
                lm_replace("    }\n}\n#endif\n\n\nconst char* lights_rad"
                    "    }\n    lm_texlights.finish();\n}\n#endif\n\n\nconst char* lights_rad")
                lm_replace("static bool     IsSpecial(const dface_t* const f)"
                    "static bool lm_vhlt_make_patch(int, Winding *, int, int);\nstatic Winding *lm_vhlt_patch_winding(const dface_t &);\nstatic bool lm_vhlt_model_offset(const float *, const float *, float *);\nstatic void lm_vhlt_prepare_model_windings(const dmodel_t *, const float *);\nstatic void lm_vhlt_finish_model_patches(bool final = false);\nstatic bool     IsSpecial(const dface_t* const f)")
                lm_replace("(float)cos(g_smoothing_value * (Q_PI / 180.0))" "lm_native_vhlt_smoothing_threshold(g_smoothing_value)")
                lm_replace("cos(g_smoothing_value * (Q_PI / 180.0))" "lm_native_vhlt_smoothing_threshold(g_smoothing_value)")
                lm_replace("(float)cos(g_smoothing_value_2 * (Q_PI / 180.0))" "lm_native_vhlt_smoothing_threshold(g_smoothing_value_2)")
                foreach(channel red green blue)
                    lm_replace("${channel} * 128" "lm_native_vhlt_scaled_parameter(${channel})")
                endforeach()
                lm_replace("(float)atof(argv[++i]) * 128" "lm_native_vhlt_scaled_parameter((float)atof(argv[++i]))")
                lm_replace("            VectorSubtract(light_origin, model_center, origin);"
                    "            if (!lm_vhlt_model_offset(light_origin, model_center, origin)) VectorSubtract(light_origin, model_center, origin);")
                lm_replace("\t\t\t\t\t\tVectorSubtract (light_origin, model_center, origin);"
                    "\t\t\t\t\t\tif (!lm_vhlt_model_offset(light_origin, model_center, origin)) VectorSubtract (light_origin, model_center, origin);")
                lm_replace("static entity_t *FindTexlightEntity (int facenum)\n{"
                    "#include \"vhlt_texlight_bridge.h\"\nstatic entity_t *FindTexlightEntity (int facenum)\n{\n    entity_t *lm_selected; if (lm_vhlt_find_texlight(facenum, lm_selected)) return lm_selected;")
                lm_replace("            w = new Winding(*f);" "            w = lm_vhlt_patch_winding(*f);")
                lm_replace("        for (j = 0; j < mod->numfaces; j++)"
                    "        lm_vhlt_prepare_model_windings(mod, origin);\n        for (j = 0; j < mod->numfaces; j++)")
                lm_replace("        }\n    }\n\n    Log(\"%i base patches\\n\", g_num_patches);"
                    "        }\n        lm_vhlt_finish_model_patches();\n    }\n    lm_vhlt_finish_model_patches(true);\n\n    Log(\"%i base patches\\n\", g_num_patches);")
                lm_replace("                VectorAdd(w->m_Points[k], origin, w->m_Points[k]);"
                    "                if (!lm_native_cuda_active()) VectorAdd(w->m_Points[k], origin, w->m_Points[k]);")
                lm_replace("{\n    const dface_t*  f = g_dfaces + fn;"
                    "{\n    if (lm_vhlt_make_patch(fn, w, style, bouncestyle)) return;\n    const dface_t*  f = g_dfaces + fn;")
                lm_replace("    MakePatches();"
                    "    lm_native_vhlt_patch_begin();\n    MakePatches();\n    lm_native_vhlt_patch_end();")
                lm_replace("\tNamedRunThreadsOnIndividual(g_numfaces, g_estimate, FindFacePositions);"
                    "\tif (!lm_native_build_cuda_position_maps()) NamedRunThreadsOnIndividual(g_numfaces, g_estimate, FindFacePositions);")
                lm_replace("\t\tpatch->leafnum = PointInLeaf (patch->origin) - g_dleafs;"
                    "\t\tif (!lm_native_cuda_active()) patch->leafnum = PointInLeaf (patch->origin) - g_dleafs;")
                lm_replace("\tEmbedLightmapInTextures ();"
                    "\t// Recovery returns the already captured lighting; BSP texture embedding is a separate output.\n\tif (!lm_native_cuda_active()) EmbedLightmapInTextures ();")
                string(APPEND code "\n#include \"vhlt_patch_geometry_bridge.h\"\n")
            endif()
        elseif(relative STREQUAL "${rad}/lightmap.cpp")
            if(family STREQUAL zhlt)
                lm_replace("}\nlightinfo_t;" "}\nlightinfo_t;\nstatic bool lm_zhlt_sample_vectors(lightinfo_t*);\nstatic bool lm_zhlt_sample_extents(lightinfo_t*);\nstatic bool lm_zhlt_sample_points(lightinfo_t*);\nstatic bool lm_zhlt_sample_query(int, int, int, int, float*, float*);\nstatic dleaf_t* lm_zhlt_sample_leaf(int, int, const float*);")
                lm_replace("static void     CalcFaceVectors(lightinfo_t* l)\n{" "static void     CalcFaceVectors(lightinfo_t* l)\n{\n    if (lm_zhlt_sample_vectors(l)) return;")
                lm_replace("static void     CalcFaceExtents(lightinfo_t* l)\n{" "static void     CalcFaceExtents(lightinfo_t* l)\n{\n    if (lm_zhlt_sample_extents(l)) return;")
                lm_replace("static void     CalcPoints(lightinfo_t* l)\n{" "static void     CalcPoints(lightinfo_t* l)\n{\n    if (lm_zhlt_sample_points(l)) return;")
                lm_replace("VectorCopy(l.surfpt[i], pos);" "if (!lm_zhlt_sample_query(facenum, i, s, t, pos, pointnormal)) { VectorCopy(l.surfpt[i], pos);")
                lm_replace("GetPhongNormal(facenum, pos, pointnormal);" "GetPhongNormal(facenum, pos, pointnormal); }")
                lm_replace("GetPhongNormal(facenum, spot, pointnormal);" "if (!lm_zhlt_sample_query(facenum, i, 0, 0, spot, pointnormal)) GetPhongNormal(facenum, spot, pointnormal);")
                lm_replace("dleaf_t*        leaf = PointInLeaf(spot);" "dleaf_t*        leaf = lm_zhlt_sample_leaf(facenum, i, spot);")
                lm_replace("DecompressVis(&g_dvisdata[leaf->visofs], pvs, sizeof(pvs));" "if (!lm_zhlt_sample_pvs(leaf, pvs, sizeof(pvs))) DecompressVis(&g_dvisdata[leaf->visofs], pvs, sizeof(pvs));")
                lm_replace("static dleaf_t* lm_zhlt_sample_leaf(int, int, const float*);" "static dleaf_t* lm_zhlt_sample_leaf(int, int, const float*); static bool lm_zhlt_sample_pvs(const dleaf_t*, unsigned char*, unsigned);")
            endif()
            lm_replace("void            CreateDirectLights()\n{" "void            CreateDirectLights()\n{\n    if (lm_native_create_cuda_lights()) return;")
            if(NOT family STREQUAL zhlt)
                lm_replace("void BuildDiffuseNormals ()\n{" "void BuildDiffuseNormals ()\n{\n    if (lm_native_build_cuda_sky()) return;")
                lm_replace("void MdlLightHack ()\n{" "void MdlLightHack ()\n{\n    if (lm_native_copy_cuda_light()) return;")
            endif()
            if(family STREQUAL vhlt)
                lm_replace("static light_flag_t SetSampleFromST(vec_t* const point,"
                    "#include \"vhlt_fragments_bridge.h\"\nstatic light_flag_t SetSampleFromST(vec_t* const point,")
                lm_replace("static void\t\tCalcPoints(lightinfo_t* l)\n{"
                    "#include \"vhlt_sample_propagation_bridge.h\"\nstatic void\t\tCalcPoints(lightinfo_t* l)\n{\n    const auto lm_surface_coordinates = lm_vhlt_prepare_surface_coordinates(l);\n    const bool lm_surface_coordinate_audit = getenv(\"LM_AUDIT_VHLT_SAMPLES\") != nullptr;")
                lm_replace("\tlight_flag_t    LuxelFlags[MAX_SINGLEMAP];" "\tlight_flag_t    LuxelFlags[MAX_SINGLEMAP] = {};")
                lm_replace("\tl->numsurfpt = w * h;\n\tfor (t = 0; t < h; t++)"
                    "\tl->numsurfpt = w * h;\n    const auto lm_surface_placements = lm_vhlt_prepare_surface_placements(l, lm_surface_coordinates);\n\tfor (t = 0; t < h; t++)")
                lm_replace("    {\n\t\tint i, n;\n\t\tint s_other, t_other;"
                    "    const auto lm_propagated = lm_vhlt_prepare_sample_propagation(l, LuxelFlags);\n    if (lm_propagated.empty() || lm_surface_coordinate_audit) {\n    {\n\t\tint i, n;\n\t\tint s_other, t_other;")
                lm_replace("\t\tl->surfpt_lightoutside[i] = (LuxelFlags[i] == LightOutside);\n\t}\n}"
                    "\t\tl->surfpt_lightoutside[i] = (LuxelFlags[i] == LightOutside);\n\t}\n    }\n    lm_vhlt_accept_sample_propagation(l, LuxelFlags, lm_propagated, lm_surface_coordinate_audit);\n}")
                lm_replace("\t\t\tus = starts + s * TEXTURE_STEP;\n\t\t\tut = startt + t * TEXTURE_STEP;\n#ifdef HLRAD_BLUR_MINIMALSQUARE\n\t\t\tvec_t square[2][2];\n\t\t\tsquare[0][0] = us - TEXTURE_STEP;\n\t\t\tsquare[0][1] = ut - TEXTURE_STEP;\n\t\t\tsquare[1][0] = us + TEXTURE_STEP;\n\t\t\tsquare[1][1] = ut + TEXTURE_STEP;\n#endif"
                    "            vec_t square[2][2];\n            const auto *lm_coordinate = lm_surface_coordinates.empty() ? nullptr : &lm_surface_coordinates.at(s + w * t);\n            if (!lm_coordinate || lm_surface_coordinate_audit) {\n                us = starts + s * TEXTURE_STEP; ut = startt + t * TEXTURE_STEP;\n                square[0][0] = us - TEXTURE_STEP; square[0][1] = ut - TEXTURE_STEP;\n                square[1][0] = us + TEXTURE_STEP; square[1][1] = ut + TEXTURE_STEP;\n            }\n            if (lm_coordinate) lm_vhlt_import_surface_coordinate(*lm_coordinate, us, ut, square, lm_surface_coordinate_audit, facenum);")
                lm_replace("            if (lm_coordinate) lm_vhlt_import_surface_coordinate(*lm_coordinate, us, ut, square, lm_surface_coordinate_audit, facenum);"
                    "            if (lm_coordinate) lm_vhlt_import_surface_coordinate(*lm_coordinate, us, ut, square, lm_surface_coordinate_audit, facenum);\n            if (!lm_surface_placements.empty()) {\n                const auto &placement = lm_surface_placements.at(s + w * t);\n                memcpy(surf, placement.point, sizeof(vec3_t));\n                memcpy(l->surfpt_position[s + w * t], placement.position, sizeof(vec3_t));\n                l->surfpt_surface[s + w * t] = int(placement.surface);\n                *pLuxelFlags = placement.found ? LightNormal : LightOutside;\n                continue;\n            }")
                lm_replace("eModelLightmodes lightmode)\n{\n#ifdef HLRAD_GROWSAMPLE"
                    "eModelLightmodes lightmode)\n{\n    light_flag_t lm_fragment_flag;\n    if (lm_vhlt_set_sample(point, position, surface, nudged, l, original_s, original_t, square, lightmode, lm_fragment_flag)) return lm_fragment_flag;\n#ifdef HLRAD_GROWSAMPLE")
                lm_replace("PointInLeaf(" "lm_vhlt_classify_leaf(")
                lm_replace("PointInLeaf (" "lm_vhlt_classify_leaf (")
                lm_replace("DecompressVis(" "lm_vhlt_decompress_vis(")
                lm_replace("#include \"qrad.h\"" "#include \"qrad.h\"\n#include \"vhlt_pvs_bridge.h\"")
                lm_replace("void            PrecompLightmapOffsets()\n{"
                    "#include \"vhlt_layout_bridge.h\"\nvoid            PrecompLightmapOffsets()\n{\n    if (lm_vhlt_prepare_layout()) return;")
                lm_replace("void            PairEdges()\n{"
                    "#include \"vhlt_smoothing_bridge.h\"\nvoid            PairEdges()\n{\n    if (lm_vhlt_build_smoothing()) return;")
                lm_replace("void            BuildFacelights(const int facenum)"
                    "#include \"vhlt_filter_bridge.h\"\nvoid            BuildFacelights(const int facenum)")
                lm_replace("    spot = l.surfpt[0];"
                    "    const bool lm_filter_gpu = lm_native_cuda_active();\n    const bool lm_filter_audit = getenv(\"LM_AUDIT_VHLT_FILTER\") != nullptr;\n    std::vector<float> lm_filtered;\n    if (lm_filter_gpu) lm_vhlt_filter_face(&l, f_styles, lm_filtered);\n    const unsigned lm_filter_slots = lm_filter_gpu ? unsigned(lm_filtered.size() / l.numsurfpt / 3) : 0;\n    spot = l.surfpt[0];")
                lm_replace("\t\tint s, t, pos;" "        if (!lm_filter_gpu || lm_filter_audit) {\n\t\tint s, t, pos;")
                lm_replace("#else\n        // get the PVS for the pos to limit the number of checks"
                    "        }\n        if (lm_filter_gpu) for (j = 0; j < int(lm_filter_slots); ++j) {\n            const float *value = lm_filtered.data() + (size_t(i) * lm_filter_slots + j) * 3;\n            if (lm_filter_audit && memcmp(fl_samples[j][i].light, value, sizeof(vec3_t)))\n                Error(\"VHLT CUDA filter differs from CPU on face %d, sample %d, style %d\", facenum, i, int(f_styles[j]));\n            memcpy(fl_samples[j][i].light, value, sizeof(vec3_t));\n        }\n#else\n        // get the PVS for the pos to limit the number of checks")
                lm_replace("\tAddSamplesToPatches ((const sample_t **)fl_samples, f_styles, facenum, &l);"
                    "    LMNativeFeedbackBatch lm_feedback;\n    const bool lm_feedback_audit = getenv(\"LM_AUDIT_VHLT_FEEDBACK\") != nullptr;\n    if (lm_filter_gpu) lm_vhlt_feedback_face((const sample_t **)fl_samples, f_styles, facenum, &l, lm_feedback);\n    if (!lm_filter_gpu || lm_feedback_audit) AddSamplesToPatches ((const sample_t **)fl_samples, f_styles, facenum, &l);")
                lm_replace("#endif\n#ifndef HLRAD_GatherPatchLight\n    if (g_numbounce > 0)"
                    "#endif\n    if (!lm_filter_gpu || lm_feedback_audit) {\n#ifndef HLRAD_GatherPatchLight\n    if (g_numbounce > 0)")
                lm_replace("#ifdef HLRAD_GatherPatchLight\n\tfor (patch = g_face_patches[facenum]; patch; patch = patch->next)"
                    "    }\n    if (lm_filter_gpu) lm_vhlt_accept_feedback(lm_feedback, facenum, lm_feedback_audit);\n#ifdef HLRAD_GatherPatchLight\n\tfor (patch = g_face_patches[facenum]; patch; patch = patch->next)")
                lm_replace("    // add an ambient term if desired"
                    "    LMNativeFinishBatch lm_finished;\n    const bool lm_finish_audit = getenv(\"LM_AUDIT_VHLT_FINISH\") != nullptr;\n    if (lm_filter_gpu) lm_vhlt_finish_face(facenum, &l, (const sample_t **)fl_samples, f_styles, lm_finished);\n    if (!lm_filter_gpu || lm_finish_audit) {\n    // add an ambient term if desired")
                lm_replace("                while ((l.numsurfpt % amt) == 0)"
                    "                while (amt >= 2 && (l.numsurfpt % amt) == 0)")
                lm_replace("\t\tfor (j = 0; j < ALLSTYLES; j++)\n\t\t{\n\t\t\tfree (fl_samples[j]);"
                    "        if (lm_filter_gpu && lm_finish_audit) lm_vhlt_audit_finish_samples(lm_finished, facenum, (const sample_t **)fl_samples, f_styles);\n\t\tfor (j = 0; j < ALLSTYLES; j++)\n\t\t{\n\t\t\tfree (fl_samples[j]);")
                lm_replace("#endif\n#ifdef HLRAD_BLUR\n\tfree (l.lmcache);"
                    "#endif\n    }\n    if (lm_filter_gpu) lm_vhlt_accept_finish(lm_finished, facenum, fl_samples, f_styles, lm_finish_audit);\n#ifdef HLRAD_BLUR\n\tfree (l.lmcache);")
                lm_replace("void CalcLightmap (lightinfo_t *l, byte *styles)"
                    "#include \"vhlt_compose_bridge.h\"\n#include \"vhlt_back_position_bridge.h\"\nvoid CalcLightmap (lightinfo_t *l, byte *styles)")
                set(vhlt_compose_source "${code}")
                string(FIND "${code}" "void CalcLightmap (lightinfo_t *l, byte *styles)" vhlt_compose_begin)
                string(SUBSTRING "${code}" ${vhlt_compose_begin} -1 vhlt_compose_tail)
                string(FIND "${vhlt_compose_tail}" "\n#endif\n#include \"vhlt_filter_bridge.h\"" vhlt_compose_length)
                if(vhlt_compose_length LESS 0)
                    message(FATAL_ERROR "Missing VHLT CalcLightmap composition boundary")
                endif()
                string(SUBSTRING "${vhlt_compose_tail}" 0 ${vhlt_compose_length} vhlt_compose_original)
                set(code "${vhlt_compose_original}")
                lm_replace("\t\t// gather light\n\t\t{"
                    "\t\t// gather light\n\t\t{\n            std::array<float, 192> lm_composed{};\n            bool lm_compose_gpu = false;\n            const bool lm_compose_audit = getenv(\"LM_AUDIT_VHLT_COMPOSE\") != nullptr;")
                lm_replace("\t#ifdef HLRAD_TRANSLUCENT\n\t\t\tif (l->translucent_b)\n\t\t\t{\n\t#ifdef HLRAD_AUTOCORING\n\t\t\t\tvec3_t sampled2[ALLSTYLES];"
                    "            if (!l->translucent_b && g_drawnudge) lm_compose_gpu = lm_native_compose_value(&sampled[0][0], nullptr, nullptr, nullptr, styles, lm_composed.data(), false, true, (blocked ? 2u : 0u) | (nudged ? 1u : 0u));\n\t#ifdef HLRAD_TRANSLUCENT\n\t\t\tif (l->translucent_b)\n\t\t\t{\n\t#ifdef HLRAD_AUTOCORING\n\t\t\t\tvec3_t sampled2[ALLSTYLES];")
                set(vhlt_compose_loop "\t#ifdef HLRAD_AUTOCORING\n\t\t\t\tfor (j = 0; j < ALLSTYLES && styles[j] != 255; j++)")
                string(FIND "${code}" "${vhlt_compose_loop}" vhlt_compose_position)
                if(vhlt_compose_position LESS 0)
                    message(FATAL_ERROR "Missing VHLT translucent composition loop")
                endif()
                string(SUBSTRING "${code}" 0 ${vhlt_compose_position} vhlt_compose_left)
                string(SUBSTRING "${code}" ${vhlt_compose_position} -1 vhlt_compose_right)
                set(code "${vhlt_compose_left}                lm_compose_gpu = lm_native_compose_value(&sampled[0][0], &sampled2[0][0], nullptr, l->translucent_v, styles, lm_composed.data(), false, g_drawnudge, (blocked ? 2u : 0u) | (nudged ? 1u : 0u));\n${vhlt_compose_right}")
                lm_replace("for (j = 0; j < ALLSTYLES && styles[j] != 255; j++)"
                    "for (j = 0; j < ALLSTYLES && styles[j] != 255 && (!lm_compose_gpu || lm_compose_audit); j++)")
                lm_replace("\t#endif\n\t\t}\n\t}\n}"
                    "\t#endif\n            if (lm_compose_gpu) lm_vhlt_accept_composition(lm_composed.data(), &sampled[0][0], styles, lm_compose_audit, facenum);\n\t\t}\n\t}\n}")
                string(REPLACE "${vhlt_compose_original}" "${code}" code "${vhlt_compose_source}")
                lm_replace("\t#ifdef HLRAD_AUTOCORING\n\t\t\tfor (j = 0; j < ALLSTYLES && patch->totalstyle_all[j] != 255; j++)"
                    "            std::array<float, 192> lm_patch_composed{};\n            const bool lm_patch_compose_audit = getenv(\"LM_AUDIT_VHLT_COMPOSE\") != nullptr;\n            const bool lm_patch_compose_gpu = lm_native_compose_value(&frontsampled[0][0], &backsampled[0][0], &patch->totallight_all[0][0], l.translucent_v, patch->totalstyle_all, lm_patch_composed.data(), true, false, 0);\n\t#ifdef HLRAD_AUTOCORING\n\t\t\tfor (j = 0; j < ALLSTYLES && patch->totalstyle_all[j] != 255 && (!lm_patch_compose_gpu || lm_patch_compose_audit); j++)")
                lm_replace("\t\t}\n\t\telse\n\t\t{\n\t\t\tGatherSampleLight (patch->origin"
                    "            if (lm_patch_compose_gpu) lm_vhlt_accept_composition(lm_patch_composed.data(), &patch->totallight_all[0][0], patch->totalstyle_all, lm_patch_compose_audit, facenum);\n\t\t}\n\t\telse\n\t\t{\n\t\t\tGatherSampleLight (patch->origin")
                lm_replace("\t\t\t\tVectorMA (patch->origin, -(g_translucentdepth+2*PATCH_HUNT_OFFSET), l.facenormal, spot2);"
                    "\t\t\t\t// Back position is initialized before the VIS/no-VIS branch.")
                lm_replace("\t\tif (l.translucent_b)\n\t\t{\n\t\t\tif (!g_visdatasize)"
                    "\t\tif (l.translucent_b)\n\t\t{\n            if (!lm_vhlt_patch_back(patch->origin, l.facenormal, spot2)) VectorMA (patch->origin, -(g_translucentdepth+2*PATCH_HUNT_OFFSET), l.facenormal, spot2);\n\t\t\tif (!g_visdatasize)")
                lm_replace("#ifdef HLRAD_GROWSAMPLE\n\t\t\t\tconst dplane_t *surfaceplane = getPlaneFromFaceNumber (surface);"
                    "#ifdef HLRAD_GROWSAMPLE\n                if (!lm_vhlt_surface_back(surface, spot, spot2)) {\n\t\t\t\tconst dplane_t *surfaceplane = getPlaneFromFaceNumber (surface);")
                lm_replace("\t\t\t\tdelete surfacewinding;\n#else"
                    "\t\t\t\tdelete surfacewinding;\n                }\n#else")
                lm_replace("static void     CalcFaceExtents(lightinfo_t* l)\n{"
                    "#include \"vhlt_sample_bridge.h\"\nstatic void     CalcFaceExtents(lightinfo_t* l)\n{\n    if (lm_vhlt_sample_extents(l)) return;")
                lm_replace("static void     CalcFaceVectors(lightinfo_t* l)\n{"
                    "static void     CalcFaceVectors(lightinfo_t* l)\n{\n    if (lm_vhlt_sample_vectors(l)) return;")
                lm_replace("void            GetPhongNormal(int facenum, const vec3_t spot, vec3_t phongnormal)\n{"
                    "void            GetPhongNormal(int facenum, const vec3_t spot, vec3_t phongnormal)\n{\n    if (lm_vhlt_lighting_normal(facenum, spot, phongnormal)) return;")
                lm_replace("VectorSubtract (vec3_origin, pointnormal, pointnormal2);"
                    "if (!lm_native_vhlt_normal(0, pointnormal, pointnormal2, true)) VectorSubtract (vec3_origin, pointnormal, pointnormal2);")
                lm_replace("VectorSubtract (vec3_origin, l.facenormal, normal2);"
                    "if (!lm_native_vhlt_normal(0, l.facenormal, normal2, true)) VectorSubtract (vec3_origin, l.facenormal, normal2);")
                lm_replace("void CalcLightmap (lightinfo_t *l, byte *styles)\n{"
                    "#include \"vhlt_cache_bridge.h\"\nvoid CalcLightmap (lightinfo_t *l, byte *styles)\n{\n    const auto lm_cache_coordinates = lm_vhlt_prepare_cache_coordinates(l);\n    if (lm_vhlt_batch_cache(l, styles, lm_cache_coordinates)) return;\n    const bool lm_cache_coordinate_audit = getenv(\"LM_AUDIT_VHLT_SAMPLES\") != nullptr;")
                lm_replace("\t\t\ts = ((i % l->lmcachewidth) - l->lmcache_offset) / (vec_t)l->lmcache_density;"
                    "            const LMVhltCacheCoordinate *lm_coordinate = lm_cache_coordinates.empty() ? nullptr : &lm_cache_coordinates.at(i);\n            if (!lm_coordinate || lm_cache_coordinate_audit) {\n\t\t\ts = ((i % l->lmcachewidth) - l->lmcache_offset) / (vec_t)l->lmcache_density;")
                lm_replace("\t\t\tnearest_t = qmax (0, qmin ((int)floor (t + 0.5), l->texsize[1]));"
                    "\t\t\tnearest_t = qmax (0, qmin ((int)floor (t + 0.5), l->texsize[1]));\n            }\n            if (lm_coordinate) lm_vhlt_import_cache_base(*lm_coordinate, s, t, s_vec, t_vec, nearest_s, nearest_t, lm_cache_coordinate_audit, facenum);")
                lm_replace("\t\t\tsquare[0][0] = l->texmins[0] * TEXTURE_STEP + ceil (s - (l->lmcache_side + 0.5) / (vec_t)l->lmcache_density) * TEXTURE_STEP - TEXTURE_STEP;"
                    "            if (!lm_coordinate || lm_cache_coordinate_audit) {\n\t\t\tsquare[0][0] = l->texmins[0] * TEXTURE_STEP + ceil (s - (l->lmcache_side + 0.5) / (vec_t)l->lmcache_density) * TEXTURE_STEP - TEXTURE_STEP;")
                lm_replace("\t\t\tsquare[1][1] = l->texmins[1] * TEXTURE_STEP + floor (t + (l->lmcache_side + 0.5) / (vec_t)l->lmcache_density) * TEXTURE_STEP + TEXTURE_STEP;"
                    "\t\t\tsquare[1][1] = l->texmins[1] * TEXTURE_STEP + floor (t + (l->lmcache_side + 0.5) / (vec_t)l->lmcache_density) * TEXTURE_STEP + TEXTURE_STEP;\n            }\n            if (lm_coordinate) lm_vhlt_import_cache_square(*lm_coordinate, square, lm_cache_coordinate_audit, facenum);")
            endif()
            lm_replace("\tif (!(tex->flags & TEX_SPECIAL))"
                "\tlm_original_grid(l->surfnum, l->texmins, l->texsize);\n\tif (!(tex->flags & TEX_SPECIAL))")
            lm_replace("\t        lb[0] *= g_colour_lightscale[0];" "            lm_native_sample(facenum, k, j, fl->numsamples, lb, minlight);\n\t        lb[0] *= g_colour_lightscale[0];")
            if(family STREQUAL zhlt)
                lm_replace("            lm_native_sample(facenum, k, j, fl->numsamples, lb, minlight);"
                    "            if (lm_native_defer_encoding(facenum, k, j, fl->numsamples, lb, minlight)) continue;\n            lm_native_sample(facenum, k, j, fl->numsamples, lb, minlight);")
                lm_replace("    hlassume(numdlights, assume_NoLights);" "    /* Zero-light probes are intentional in the inverse solver. */")
            else()
                lm_replace("\t\t\tif (f->styles[0] != 0)"
                    "            if (lm_native_defer_encoding(facenum, k, j, fl->numsamples, lb, minlight)) continue;\n\t\t\tif (f->styles[0] != 0)")
            endif()
            string(FIND "${code}" "static void     GatherSampleLight(" direct_start)
            if(direct_start LESS 0)
                message(FATAL_ERROR "Missing native direct-light hook in ${relative}")
            endif()
            string(SUBSTRING "${code}" ${direct_start} -1 direct_tail)
            string(FIND "${direct_tail}" "\n{" direct_body)
            math(EXPR direct_length "${direct_body} + 2")
            string(SUBSTRING "${direct_tail}" 0 ${direct_length} direct_signature)
            set(direct_args "texlightgap_surfacenum, miptex, step")
            if(family STREQUAL zhlt)
                set(direct_args "input_facenum, 0, 0")
            endif()
            lm_replace("${direct_signature}" "${direct_signature}\n    if (lm_native_direct_query(${direct_args}, pos, normal, pvs, &sample[0][0], styles)) return;")
            set(code "// RadBruter raw-sample observation hook, September 2026.\n#include \"runtime.h\"\n#include \"compiler.h\"\n${code}\n#include \"native_direct_bridge.h\"\n")
            string(APPEND code "\n#include \"native_lights_bridge.h\"\n")
            if(family STREQUAL zhlt)
                string(APPEND code "\n#include \"zhlt_samples_bridge.h\"\n")
                string(APPEND code "\n#include \"zhlt_facelight_bridge.h\"\n")
            endif()
        elseif(relative STREQUAL "${rad}/qradutil.cpp" AND family STREQUAL vhlt)
            lm_replace("void            MakeBackplanes()\n{"
                "static bool lm_vhlt_make_backplanes();\nvoid            MakeBackplanes()\n{\n    if (lm_vhlt_make_backplanes()) return;")
            lm_replace("static positionmap_t g_face_positions[MAX_MAP_FACES];"
                "static positionmap_t g_face_positions[MAX_MAP_FACES];\nstatic bool lm_vhlt_position_map(int);")
            lm_replace("{\n\tdface_t *f;\n\tpositionmap_t *map;"
                "{\n    if (lm_vhlt_position_map(facenum)) return;\n\tdface_t *f;\n\tpositionmap_t *map;")
            string(PREPEND code "#include \"compiler.h\"\n")
            string(APPEND code "\n#include \"vhlt_positions_bridge.h\"\n")
        elseif(relative STREQUAL "${rad}/trace.cpp" AND family STREQUAL zhlt)
            string(APPEND code "\n#include \"native_legacy_trace_bridge.h\"\n")
        elseif(relative STREQUAL "${rad}/trace.cpp" AND NOT family STREQUAL zhlt)
            if(family STREQUAL vhlt)
                lm_replace("void CreateOpaqueNodes ()\n{"
                    "static bool lm_vhlt_make_opaque_scene();\nvoid CreateOpaqueNodes ()\n{\n    if (lm_vhlt_make_opaque_scene()) return;")
                string(PREPEND code "#include \"compiler.h\"\n")
                string(APPEND code "\n#include \"vhlt_opaque_bridge.h\"\n")
            endif()
            string(APPEND code "\n#include \"native_trace_bridge.h\"\n")
        elseif(relative STREQUAL "${rad}/studio.cpp" AND family STREQUAL sdhlt)
            string(APPEND code "\n#include \"native_studio_bridge.h\"\n")
        elseif(relative STREQUAL "${rad}/lerp.cpp" AND NOT family STREQUAL zhlt)
            string(APPEND code "\n#include \"native_interpolation_bridge.h\"\n")
            if(family STREQUAL vhlt)
                string(APPEND code "\n#include \"vhlt_triangulation_bridge.h\"\n")
            endif()
        elseif(relative STREQUAL "${rad}/lerp.cpp" AND family STREQUAL zhlt)
            string(APPEND code "\n#include \"zhlt_interpolation_bridge.h\"\n")
        elseif(relative STREQUAL "${rad}/loadtextures.cpp")
            lm_replace("\t\t{\n\t\t\tvec3_t total;" "\t\tif (!lm_native_cuda_active() || getenv(\"LM_AUDIT_NATIVE_REFLECTIVITY\"))\n\t\t{\n\t\t\tvec3_t total;")
            lm_replace("\tif (!g_notextures)\n\t{\n\t\tLog (\"%i textures referenced" "\tlm_native_cuda_reflectivity();\n\tif (!g_notextures)\n\t{\n\t\tLog (\"%i textures referenced")
            string(PREPEND code "#include \"compiler.h\"\n")
            # Missing reflectivity must not silently turn into a gray texture.
            lm_replace("Warning (\"Texture '%s': texture is not found in wad files.\", tex->name);"
                "Error (\"Texture '%s' is missing; supply its WAD directory with --waddir.\", tex->name);")
        endif()
        if(family STREQUAL zhlt)
            string(REPLACE "strcpy_s(" "strcpy(" code "${code}")
            string(REPLACE "sprintf_s(" "sprintf(" code "${code}")
            string(REPLACE "sscanf_s(" "sscanf(" code "${code}")
            string(REPLACE "_strlwr(" "strlwr(" code "${code}")
            foreach(function strdup open read close unlink)
                string(REPLACE "_${function}(" "${function}(" code "${code}")
            endforeach()
            string(REPLACE "q_entry((int)pParam);" "q_entry(int(reinterpret_cast<intptr_t>(pParam)));" code "${code}")
            string(REPLACE "ThreadEntryStub, (void*)i" "ThreadEntryStub, reinterpret_cast<void*>(intptr_t(i))" code "${code}")
            string(REPLACE "(int)tnodes" "(uintptr_t)tnodes" code "${code}")
            if(relative STREQUAL "common/threads.cpp")
                set(code "#include <cstdint>\n${code}")
            endif()
            if(relative STREQUAL "common/cmdlib.cpp")
                set(code "#include <algorithm>\nusing std::max;\n${code}")
            endif()
            if(relative STREQUAL "${rad}/mathutil.cpp")
                string(REPLACE "inline " "" code "${code}")
                string(REPLACE "INLINE " "" code "${code}")
            endif()
        endif()
        if(WIN32 AND relative STREQUAL "common/filelib.cpp")
            set(code "#include \"platform_io.h\"\n#define fopen lm_fopen\n${code}")
        endif()
        if(WIN32 AND relative STREQUAL "common/win32fix.h")
            string(REPLACE "#define vsnprintf _vsnprintf" "/* The UCRT supplies vsnprintf. */" code "${code}")
            string(REPLACE "#define snprintf  _snprintf" "/* The UCRT supplies snprintf. */" code "${code}")
        endif()
        if(WIN32)
            string(REGEX REPLACE "__asm[ \t\n]*\\{[ \t\n]*int 3;?[ \t\n]*\\}" "__debugbreak();" code "${code}")
        endif()
        if(relative STREQUAL "common/threads.cpp")
            string(REPLACE "q_entry((int)pParam);" "q_entry(int(reinterpret_cast<intptr_t>(pParam)));" code "${code}")
            string(REPLACE "(LPVOID) i," "reinterpret_cast<LPVOID>(intptr_t(i))," code "${code}")
        endif()
        if(family STREQUAL sdhlt AND relative STREQUAL "${rad}/meshtrace.h")
            string(REPLACE "((t *)((byte *)l - (int)(long int)&(((t *)0)->m)))"
                "reinterpret_cast<t *>(reinterpret_cast<byte *>(l) - offsetof(t, m))" code "${code}")
        endif()
        if(family STREQUAL sdhlt AND relative STREQUAL "${rad}/stringlib.cpp")
            string(REPLACE "register " "" code "${code}")
        endif()
        if(NOT family STREQUAL zhlt AND relative STREQUAL "common/winding.cpp")
            lm_replace("Winding::Winding(UINT32 numpoints)\n{\n    hlassert(numpoints >= 3);"
                "Winding::Winding(UINT32 numpoints)\n{\n    // Clipping a sample fragment can produce an empty winding.\n    hlassert(numpoints == 0 || numpoints >= 3);")
        endif()
        if(NOT family STREQUAL zhlt AND relative STREQUAL "common/bspfile.cpp")
            lm_replace("void GetFaceExtents (int facenum, int mins_out[2], int maxs_out[2])\n{"
                "void GetFaceExtents (int facenum, int mins_out[2], int maxs_out[2])\n{\n    int original_size[2];\n    if (lm_original_grid(facenum, mins_out, original_size)) {\n        maxs_out[0] = mins_out[0] + original_size[0];\n        maxs_out[1] = mins_out[1] + original_size[1];\n        return;\n    }")
            set(code "#include \"runtime.h\"\n${code}")
        endif()
        if(family STREQUAL zhlt AND relative STREQUAL "common/bspfile.cpp")
            lm_replace("void            DecompressVis(const byte* src, byte* const dest, const unsigned int dest_length)\n{"
                "void            DecompressVis(const byte* src, byte* const dest, const unsigned int dest_length)\n{\n    if (!lm_decode_pvs(g_dvisdata, g_visdatasize, src, g_dmodels[0].visleafs, dest, (g_numleafs + 7) / 8, dest_length)) Error(\"Invalid compressed world visibility row\");\n    return;")
            set(code "#include \"pvs.h\"\n${code}")
        endif()
        if(family STREQUAL zhlt AND (relative STREQUAL "hlrad/sparse.cpp" OR relative STREQUAL "hlrad/vismatrix.cpp"))
            lm_replace("NamedRunThreadsOn(g_numleafs - 1, g_estimate, BuildVisLeafs);"
                "NamedRunThreadsOn(g_dmodels[0].visleafs, g_estimate, BuildVisLeafs);")
            lm_replace("        srcleaf = &g_dleafs[i];" "        srcleaf = &g_dleafs[i];\n        if (!srcleaf->nummarksurfaces) continue;")
        endif()
        set(code "// Modified for RadBruter native transport and Linux/64-bit portability, September 2026.\n${code}")
        set(previous "")
        if(EXISTS "${generated}/${relative}")
            file(READ "${generated}/${relative}" previous)
        endif()
        if(NOT previous STREQUAL code)
            file(WRITE "${generated}/${relative}" "${code}")
        endif()
        if(relative MATCHES "\\.cpp$")
            list(APPEND sources "${generated}/${relative}")
        endif()
    endforeach()
    add_executable(radbruter-${family} ${sources} "${CMAKE_SOURCE_DIR}/src/compiler.cpp")
    set_target_properties(radbruter-${family} PROPERTIES CXX_STANDARD 17
        RUNTIME_OUTPUT_DIRECTORY "${RB_OUTPUT_DIR}/bin")
    target_include_directories(radbruter-${family} PRIVATE "${generated}/common" "${generated}/template" "${generated}/${rad}" "${CMAKE_SOURCE_DIR}/src")
    string(TOUPPER "${family}" upper_family)
    target_compile_definitions(radbruter-${family} PRIVATE LM_NATIVE_WORKER LM_${upper_family}
        LM_COMPILER_NAME="${family}" LM_COMPILER_COMMIT="${commit}"
        NDEBUG STDC_HEADERS SIZEOF_CHARP=8)
    if(WIN32)
        target_compile_definitions(radbruter-${family} PRIVATE SYSTEM_WIN32 VERSION_64BIT)
    else()
        target_compile_definitions(radbruter-${family} PRIVATE VERSION_LINUX SYSTEM_POSIX STDC_HEADERS
            HAVE_FCNTL_H HAVE_PTHREAD_H HAVE_STDDEF_H HAVE_SYS_RESOURCE_H HAVE_SYS_STAT_H
            HAVE_SYS_TIME_H HAVE_UNISTD_H)
    endif()
    if(family STREQUAL sdhlt)
        target_compile_definitions(radbruter-${family} PRIVATE SDHLRAD)
    else()
        target_compile_definitions(radbruter-${family} PRIVATE HLRAD)
    endif()
    if(MSVC)
        target_compile_options(radbruter-${family} PRIVATE "$<$<NOT:$<CONFIG:Debug>>:/O2>" /fp:strict /W3 /FIclimits /FIcstdint /FIintrin.h)
    else()
        target_compile_options(radbruter-${family} PRIVATE -O2 -fno-strict-aliasing -ffp-contract=off "SHELL:-include climits" "SHELL:-include cstdint" -Wno-write-strings -Wno-register -Wno-deprecated-declarations)
    endif()
    target_link_libraries(radbruter-${family} PRIVATE lm_platform)
    add_dependencies(radbruter radbruter-${family})
    if(family STREQUAL zhlt OR family STREQUAL vhlt)
        add_library(rb_${family}_avx2 SHARED ${sources} "${CMAKE_SOURCE_DIR}/src/compiler.cpp")
        set_target_properties(rb_${family}_avx2 PROPERTIES CXX_STANDARD 17 PREFIX ""
            OUTPUT_NAME radbruter-${family}-avx2 RUNTIME_OUTPUT_DIRECTORY "${RB_OUTPUT_DIR}/bin"
            LIBRARY_OUTPUT_DIRECTORY "${RB_OUTPUT_DIR}/bin")
        target_include_directories(rb_${family}_avx2 PRIVATE $<TARGET_PROPERTY:radbruter-${family},INCLUDE_DIRECTORIES>)
        target_compile_options(rb_${family}_avx2 PRIVATE $<TARGET_PROPERTY:radbruter-${family},COMPILE_OPTIONS>)
        target_compile_definitions(rb_${family}_avx2 PRIVATE RB_AVX2_CORE $<TARGET_PROPERTY:radbruter-${family},COMPILE_DEFINITIONS>)
        target_link_libraries(rb_${family}_avx2 PRIVATE lm_platform)
        if(MSVC)
            target_compile_options(rb_${family}_avx2 PRIVATE /arch:AVX2 /GL-)
        else()
            target_compile_options(rb_${family}_avx2 PRIVATE -mavx2 -fno-lto)
            set_target_properties(rb_${family}_avx2 PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
        endif()
        add_dependencies(radbruter-${family} rb_${family}_avx2)
    endif()
endforeach()
