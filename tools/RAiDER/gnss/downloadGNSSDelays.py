# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# Author: Jeremy Maurer, Simran Sangha, & David Bekaert
# Copyright 2019, by the California Institute of Technology. ALL RIGHTS
# RESERVED. United States Government Sponsorship acknowledged.
#
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
import itertools
import multiprocessing as mp
import os

import pandas as pd

from RAiDER.getStationDelays import get_station_data
from RAiDER.logger import logger, logging
from RAiDER.models.customExceptions import NoStationDataFoundError
from RAiDER.utilFcns import requests_retry_session


# base URL for UNR repository
_UNR_URL = 'https://geodesy.unr.edu/'
NEW_STATION_FILENAME = 'gnssStationList_overbbox'


def get_station_list(
    bbox=None,
    stationFile=None,
    writeLoc=None,
    name_appendix='',
    writeStationFile=True,
):
    """
    Creates a list of stations inside a lat/lon bounding box from a source.

    Args:
        bbox: list of float     - length-4 list of floats that describes a
                                  bounding box. Format is S N W E
        stationFile: str        - Name of a .csv or .txt file to read
                                  containing station IDs
        writeStationFile: bool  - Whether to write out the station dataframe
                                  to a .csv file
        writeLoc: string        - Directory to write data
        name_appendix: str      - name to append to output file

    Returns:
        stations: list of strings        - station IDs to access
        output_file: string or dataframe - file to write delays
    """
    if stationFile is not None:
        try:
            station_data = pd.read_csv(stationFile)
            if 'ID' not in station_data.columns:
                if len(station_data.columns) == 1:
                    ids = (
                        pd.read_csv(stationFile, header=None)
                        .iloc[:, 0]
                        .dropna()
                        .astype(str)
                        .str.strip()
                    )
                    station_data = pd.DataFrame(
                        {'ID': [s for s in ids if s]}
                    )
                else:
                    raise ValueError("Missing 'ID' column")
        except Exception:
            with open(stationFile) as f:
                lines = [
                    line.strip().split() for line in f if line.strip()
                ]
            if lines and 'ID' in lines[0]:
                station_data = pd.DataFrame(lines[1:], columns=lines[0])
            else:
                station_data = pd.DataFrame(
                    {'ID': [parts[0] for parts in lines]}
                )
    else:
        station_data = get_stats_by_llh(llhBox=bbox)

    # write to file and pass final stations list
    if writeStationFile:
        output_file = os.path.join(
            writeLoc or os.getcwd(),
            NEW_STATION_FILENAME + name_appendix + '.csv',
        )
        station_data.to_csv(output_file, index=False)

    return (
        list(station_data['ID'].values),
        [output_file if writeStationFile else station_data][0],
    )


def get_stats_by_llh(llhBox=None, baseURL=_UNR_URL):
    """
    Pull lat, lon, height for stations inside the bounding box from 
    both legacy and IGS20 UNR holdings. Prioritizes IGS20 coordinates.
    """
    if llhBox is None:
        llhBox = [-90, 90, -180, 180]

    url_legacy = f'{baseURL}NGLStationPages/llh.out'
    url_igs20 = f'{baseURL}gps_timeseries/IGS20/llh/llh.out'
    col_names = ['ID', 'Lat', 'Lon', 'Hgt_m']

    # Validate the bounding box convention before any network access so bad
    # input fails fast rather than after downloading the station holdings.
    W, E = llhBox[2], llhBox[3]
    if (W > 180.) or (E > 180.):
        raise ValueError(
            f"Check input -b:{llhBox} longitudes appear to be in the "
            "[0, 360] convention. Expected [-180, 180] convention."
        )

    # 1. Fetch IGS20 list
    try:
        stat_igs = pd.read_csv(url_igs20, sep=r'\s+', names=col_names)
        stat_igs['archive'] = 'igs20'
    except Exception as e:
        logger.warning("Failed to fetch IGS20 llh.out: %s", e)
        stat_igs = pd.DataFrame(columns=col_names + ['archive'])

    # 2. Fetch Legacy list
    try:
        stat_leg = pd.read_csv(url_legacy, sep=r'\s+', names=col_names)
        stat_leg['archive'] = 'legacy'
    except Exception as e:
        logger.warning("Failed to fetch legacy llh.out: %s", e)
        stat_leg = pd.DataFrame(columns=col_names + ['archive'])

    # 3. Merge and prioritize IGS20
    stats_combined = pd.concat([stat_igs, stat_leg], ignore_index=True)
    stats_combined = (
        stats_combined.drop_duplicates(subset=['ID'], keep='first')
        .reset_index(drop=True)
    )

    # Convert lons from [-360, 0] to [-180, 180]
    stats_combined['Lon'] = ((stats_combined['Lon'].values + 180) % 360) - 180

    stats_combined = filterToBBox(stats_combined, llhBox)

    return stats_combined


def download_tropo_delays(
    stats,
    years,
    gps_repo='UNR',
    writeDir='.',
    numCPUs=8,
    download=False,
) -> None:
    """
    Check for and download GNSS tropospheric delays from an archive. If
    download is True then files will be physically downloaded, but this
    is not necessary as data can be virtually accessed.

    Args:
        stats: stations     - Stations to access
        years: list of int  - A list of years to be downloaded
        gps_repo: string    - SNWE bounds target area to ensure weather model contains them
        writeDir: string    - False if preprocessing weather model data
        numCPUs: int        - whether to write debug plots
        download: bool      - True if you want to download even when the weather model exists

    Returns:
        None
    """
    # argument checking
    if not isinstance(stats, (list, str)):
        raise TypeError('stats should be a string or a list of strings')
    if not isinstance(years, (list, int)):
        raise TypeError('years should be an int or a list of ints')

    # Iterate over stations and years and check or download data
    stat_year_tup = itertools.product(stats, years)
    stat_year_tup = ((*tup, writeDir, download) for tup in stat_year_tup)

    # Parallelize remote querying of station locations
    results = []
    with mp.Pool(numCPUs) as multipool:
        # only record valid path
        if gps_repo == 'UNR':
            results = [fileurl for fileurl in multipool.starmap(download_UNR, stat_year_tup) if fileurl['path']]
        else:
            raise NotImplementedError(f'download_tropo_delays: gps_repo "{gps_repo}" not yet implemented')

    # Write results to file
    if len(results) == 0:
        raise NoStationDataFoundError(station_list=stats, years=years)
    statDF = pd.DataFrame(results).set_index('ID')
    statDF.to_csv(os.path.join(writeDir, f'{gps_repo}{NEW_STATION_FILENAME}_withpaths.csv'))


def download_UNR(statID, year, writeDir=".", download=False, baseURL=_UNR_URL):
    """
    Download a zip file containing tropospheric delays for a given
    station and year, with a fallback to the legacy archive.

    The URL format is:
        http://geodesy.unr.edu/gps_timeseries/IGS20/trop/<ssss>/
        <ssss>.<yyyy>.trop.zip

    Parameters
    ----------
    statID : str
        4-character station identifier.
    year : int or str
        4-digit year.
    writeDir : str, optional
        Directory to write the downloaded file. Defaults to current
        directory.
    download : bool, optional
        If True, download the file. Otherwise, only check if it exists
        remotely.
    baseURL : str, optional
        Base URL for the UNR repository.

    Returns
    -------
    dict
        Dictionary with keys 'ID', 'year', and 'path'.
    """
    if baseURL not in [_UNR_URL]:
        raise NotImplementedError(
            f"Data repository {baseURL} has not yet been implemented"
        )

    stat_upper = statID.upper()

    # First attempt: IGS20 framework
    url_igs20 = (
        f"{baseURL}gps_timeseries/IGS20/trop/"
        f"{stat_upper}/{stat_upper}.{year}.trop.zip"
    )

    # Fallback: Legacy operational framework
    url_legacy = (
        f"{baseURL}gps_timeseries/trop/"
        f"{stat_upper}/{stat_upper}.{year}.trop.zip"
    )

    logger.debug("Checking station %s in %s", statID, year)

    if download:
        filename = f"{stat_upper}.{year}.trop.zip"
        save_loc = os.path.abspath(os.path.join(writeDir, filename))

        # Try IGS20 first
        filepath = download_url(url_igs20, save_loc)

        # If IGS20 is missing, try legacy
        if not filepath:
            logger.debug(
                "IGS20 not found for %s in %s. Trying legacy.",
                statID,
                year,
            )
            filepath = download_url(url_legacy, save_loc)

        # If BOTH fail, just log a warning. Do not raise ValueError.
        if not filepath:
            logger.warning(
                "Skipping %s: Not found in either archive for %s.",
                statID,
                year,
            )

    else:
        filepath = check_url(url_igs20)
        if not filepath:
            logger.debug(
                "IGS20 not found for %s in %s. Checking legacy.",
                statID,
                year,
            )
            filepath = check_url(url_legacy)
            
        if not filepath:
            logger.warning(
                "Skipping %s: Not found in either archive for %s.",
                statID,
                year,
            )

    # If filepath is None/False, the caller's list comprehension will safely
    # ignore this dictionary because of `if fileurl['path']`
    return {"ID": statID, "year": year, "path": filepath}


def download_url(url, save_path, chunk_size=2048):
    """
    Download a file from a URL. Modified from
    https://stackoverflow.com/questions/9419162/download-returned-zip-file-from-url.
    """
    session = requests_retry_session()
    r = session.get(url, stream=True)

    if r.status_code == 404:
        return ''
    else:
        logger.debug('Beginning download of %s to %s', url, save_path)
        with open(save_path, 'wb') as fd:
            for chunk in r.iter_content(chunk_size=chunk_size):
                fd.write(chunk)
        logger.debug('Completed download of %s to %s', url, save_path)
        return save_path


def check_url(url):
    """
    Check whether a file exists at a URL. Modified from
    https://stackoverflow.com/questions/9419162/download-returned-zip-file-from-url.
    """
    session = requests_retry_session()
    r = session.head(url)
    if r.status_code == 404:
        url = ''
    return url


def in_box(lat, lon, llhbox):
    """Checks whether the given lat, lon pair are inside the bounding box llhbox."""
    return lat < llhbox[1] and lat > llhbox[0] and lon < llhbox[3] and lon > llhbox[2]


def fix_lons(lon, to360: bool = False):
    """
    Convert longitude values between [-180, 180] and [0, 360] conventions.

    Parameters
    ----------
    lon : float or array-like
        Input longitude(s) in degrees.
    to360 : bool, optional
        If True, convert from [-180, 180] to [0, 360].
        If False (default), convert from [0, 360] to [-180, 180].

    Returns
    -------
    float or array-like
        Normalized longitude(s) in the specified range.
    """
    if to360:
        # Input sanity check
        if lon < -180 or lon > 180:
            raise ValueError(
                f"Longitude {lon} outside valid [-180, 180] bounds. "
                "Check input."
            )

        # Convert from [-180, 180] → [0, 360]
        fixed = ((lon + 180) % 360)
        # Handle the special wrap case: -180 → 0, 180 → 360
        if lon == -180:
            fixed = 0
        elif lon == 180:
            fixed = 360
        return fixed

    # Convert from [0, 360] → [-180, 180]
    # Input sanity check
    if lon < 0 or lon > 360:
        raise ValueError(
            f"Longitude {lon} outside valid [0, 360] bounds. "
            "Check input."
        )

    fixed = (lon % 360) - 180
    # Handle edge cases explicitly: 0 → -180, 360 → 180
    if lon == 0:
        fixed = -180
    elif lon == 360:
        fixed = 180

    return fixed


def get_ID(line):
    """Pulls the station ID, lat, lon, and height for a given entry in the UNR text file."""
    stat_id, lat, lon, height = line.split()[:4]
    return stat_id, float(lat), float(lon), float(height)


def main(inps=None) -> None:
    """Main workflow for querying supported GPS repositories for zenith delay information."""
    try:
        dateList = inps.date_list
        returnTime = inps.time
    except:
        dateList = inps.dateList
        returnTime = inps.returnTime

    station_file = inps.station_file
    if (station_file is not None) and not os.path.isfile(station_file):
        raise FileNotFoundError(f'File {station_file} does not exist.')

    bounding_box = inps.bounding_box
    gps_repo = inps.gps_repo
    out = inps.out
    download = inps.download
    cpus = inps.cpus
    verbose = inps.verbose

    if verbose:
        logger.setLevel(logging.DEBUG)

    # Create specified output directory if it does not exist.
    if not os.path.exists(out):
        os.mkdir(out)

    # Setup bounding box
    if bounding_box:
        bbox = parse_bbox(bounding_box)
    # If bbox not specified, query stations across the entire globe
    else:
        bbox = [-90, 90, -180, 180]

    # Handle station query
    stats, statdf = get_stats(bbox, out, station_file)

    # iterate over years
    years = list(set([i.year for i in dateList]))
    download_tropo_delays(stats, years, gps_repo=gps_repo, writeDir=out, download=download)

    # Combine station data with URL info
    paths_file = os.path.join(
        out, f"{gps_repo}{NEW_STATION_FILENAME}_withpaths.csv"
    )

    pathsdf = pd.read_csv(paths_file)

    pathsdf = pd.merge(
        left=pathsdf,
        right=statdf,
        how='left',
        left_on='ID',
        right_on='ID',
    )

    # Drop duplicates based on ID, year, and path only
    pathsdf = pathsdf.drop_duplicates(subset=['ID', 'year', 'path'])

    # sort for consistent ordering
    pathsdf = pathsdf.sort_values(by=['ID', 'year', 'path'], ascending=True)

    # Write cleaned DataFrame back to file
    pathsdf.to_csv(paths_file, index=False)

    del statdf, pathsdf

    # Extract delays for each station
    dateList = [k.strftime('%Y-%m-%d') for k in dateList]
    get_station_data(
        os.path.join(out, f'{gps_repo}{NEW_STATION_FILENAME}_withpaths.csv'),
        dateList,
        gps_repo=gps_repo,
        numCPUs=cpus,
        outDir=out,
        returnTime=returnTime,
    )

    logger.debug('Completed processing')


def parse_bbox(bounding_box):
    """Parse bounding box arguments."""
    if isinstance(bounding_box, str) and not os.path.isfile(bounding_box):
        try:
            bbox = [float(val) for val in bounding_box.split()]
        except ValueError:
            raise Exception('Cannot understand the --bbox argument. String input is incorrect or path does not exist.')
    elif isinstance(bounding_box, list):
        bbox = bounding_box

    else:
        raise Exception('Passing a file with a bounding box not yet supported.')

    return bbox


def get_stats(bbox, out, station_file):
    """Pull the stations needed."""
    if bbox[3] < bbox[2]:
        raise ValueError(
            f"Check input -b {bbox}: longitudes appear to be flipped."
        )

    stats, statdata = get_station_list(bbox=bbox,
        stationFile=station_file,
        writeStationFile=False)

    statdata.to_csv(NEW_STATION_FILENAME + '.csv', index=False)
    return stats, statdata


def filterToBBox(stations, llhBox):
    """
    Filter a DataFrame of stations by latitude and longitude.

    Notes
    -----
    The `llhBox` and `stations` longitude format should be in [-180, 180].

    Parameters
    ----------
    stations : pandas.DataFrame
        DataFrame containing "Lat" and "Lon" (or similar) columns.
    llhBox : list[float]
        Four-element list defining [S, N, W, E] bounding box.

    Returns
    -------
    pandas.DataFrame
        Subset of stations within the specified bounding box.
    """
    S, N, W, E = llhBox

    if (W > 180.) or (E > 180.):
        raise ValueError(
            f"Check input -b:{llhBox} longitudes appear to be in the "
            "[0, 360] convention. Expected [-180, 180] convention."
        )

    # For a user-provided file, check possible column names
    keys = stations.columns
    lat_keys = ["lat", "latitude", "Lat", "Latitude"]
    lon_keys = ["lon", "longitude", "Lon", "Longitude"]

    index = None
    for k, key in enumerate(lat_keys):
        if key in list(keys):
            index = k
            break

    if index is None:
        raise KeyError(
            "filterToBBox: No valid column names found for latitude "
            "and longitude."
        )

    lon_key = lon_keys[index]
    lat_key = lat_keys[index]

    mask = (
        (stations[lat_key] > S)
        & (stations[lat_key] < N)
        & (stations[lon_key] < E)
        & (stations[lon_key] > W)
    )

    return stations[mask]
