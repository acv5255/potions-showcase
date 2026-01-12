rule download_camels_data:
    output:
        "./data/raw/camels_streamflow.zip",
        "./data/raw/camels_daymet_meteo.zip",
        "./data/raw/camels_attributes.zip",
    run:


        "echo 'Don't have a command yet'"
